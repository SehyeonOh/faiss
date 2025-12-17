# FAISS ScalarQuantizer QT_8bit 조사 보고서

## 1. 개요

FAISS의 ScalarQuantizer는 부동 소수점 벡터를 낮은 비트의 정수 코드로 양자화하는 기능을 제공합니다.
QT_8bit는 각 차원(component)을 8비트(1바이트)로 양자화합니다.

### 파일 위치
- **헤더**: `faiss/impl/ScalarQuantizer.h`
- **구현**: `faiss/impl/ScalarQuantizer.cpp`
- **인덱스**: `faiss/IndexScalarQuantizer.h`, `faiss/IndexScalarQuantizer.cpp`

---

## 2. QuantizerType 종류

```cpp
enum QuantizerType {
    QT_8bit,              // 8 bits per component (Non-uniform)
    QT_4bit,              // 4 bits per component (Non-uniform)
    QT_8bit_uniform,      // 8 bits, shared range for all dimensions
    QT_4bit_uniform,      // 4 bits, shared range for all dimensions
    QT_fp16,              // IEEE 754 half-precision
    QT_8bit_direct,       // fast indexing of uint8s (no training)
    QT_6bit,              // 6 bits per component
    QT_bf16,              // bfloat16
    QT_8bit_direct_signed // signed int8 [-128, 127]
};
```

**QT_8bit vs QT_8bit_uniform 차이점:**
| 항목 | QT_8bit | QT_8bit_uniform |
|------|---------|-----------------|
| 범위 | 차원별 개별 범위 | 모든 차원 공유 범위 |
| trained 크기 | 2d (vmin[d] + vdiff[d]) | 2 (vmin, vdiff) |
| 정밀도 | 높음 (차원별 최적화) | 낮음 (단일 범위) |
| 메모리 오버헤드 | 높음 | 낮음 |

---

## 3. Training (학습) 방식

### 3.1 RangeStat 옵션

```cpp
enum RangeStat {
    RS_minmax,    // [min - rs*(max-min), max + rs*(max-min)]
    RS_meanstd,   // [mean - std * rs, mean + std * rs]
    RS_quantiles, // [Q(rs), Q(1-rs)]
    RS_optim,     // alternate optimization of reconstruction error
};
```

### 3.2 train 메서드 (ScalarQuantizer.cpp:2016)

```cpp
void ScalarQuantizer::train(size_t n, const float* x) {
    int bit_per_dim = (qtype == QT_8bit) ? 8 : ...;  // QT_8bit는 8비트

    switch (qtype) {
        case QT_8bit:
            // Non-uniform training: 각 차원별 독립적 범위 계산
            train_NonUniform(rangestat, rangestat_arg, n, d, 1 << 8, x, trained);
            break;
        case QT_8bit_uniform:
            // Uniform training: 모든 차원 공유 범위
            train_Uniform(rangestat, rangestat_arg, n * d, 1 << 8, x, trained);
            break;
    }
}
```

### 3.3 train_NonUniform 함수 (ScalarQuantizer.cpp:1092)

QT_8bit에서 사용하는 핵심 학습 함수입니다.

```cpp
void train_NonUniform(RangeStat rs, float rs_arg, idx_t n, int d, int k,
                      const float* x, std::vector<float>& trained) {
    trained.resize(2 * d);  // d개 vmin + d개 vdiff
    float* vmin = trained.data();
    float* vmax = trained.data() + d;

    if (rs == RS_minmax) {
        // 1단계: 각 차원별 최소/최대값 찾기
        memcpy(vmin, x, sizeof(*x) * d);  // 첫 벡터로 초기화
        memcpy(vmax, x, sizeof(*x) * d);

        for (size_t i = 1; i < n; i++) {
            const float* xi = x + i * d;
            for (size_t j = 0; j < d; j++) {
                if (xi[j] < vmin[j]) vmin[j] = xi[j];
                if (xi[j] > vmax[j]) vmax[j] = xi[j];
            }
        }

        // 2단계: 범위 확장 (rs_arg 비율만큼)
        float* vdiff = vmax;  // vmax를 vdiff로 재사용
        for (size_t j = 0; j < d; j++) {
            float vexp = (vmax[j] - vmin[j]) * rs_arg;
            vmin[j] -= vexp;   // 최소값을 더 낮게
            vmax[j] += vexp;   // 최대값을 더 높게
            vdiff[j] = vmax[j] - vmin[j];  // 범위(차이) 저장
        }
    }
    // RS_meanstd, RS_quantiles, RS_optim은 train_Uniform을 차원별로 호출
}
```

**trained 벡터 구조 (QT_8bit):**
```
[vmin[0], vmin[1], ..., vmin[d-1], vdiff[0], vdiff[1], ..., vdiff[d-1]]
 └────────────── d개 ───────────┘  └────────────── d개 ───────────────┘
```

---

## 4. Encoding (양자화) 방식

### 4.1 Codec8bit 구조체 (ScalarQuantizer.cpp:78)

```cpp
struct Codec8bit {
    // 인코딩: [0, 1] -> [0, 255]
    static void encode_component(float x, uint8_t* code, int i) {
        code[i] = (int)(255 * x);
    }

    // 디코딩: [0, 255] -> [0, 1] (중앙값 보정 포함)
    static float decode_component(const uint8_t* code, int i) {
        return (code[i] + 0.5f) / 255.0f;
    }
};
```

### 4.2 QuantizerTemplate (NON_UNIFORM) - encode_vector

실제 양자화가 수행되는 핵심 메서드입니다 (ScalarQuantizer.cpp:483):

```cpp
void encode_vector(const float* x, uint8_t* code) const {
    for (size_t i = 0; i < d; i++) {
        float xi = 0;
        if (vdiff[i] != 0) {
            // 1. 정규화: 원래 값 -> [0, 1] 범위로 변환
            xi = (x[i] - vmin[i]) / vdiff[i];

            // 2. 클램핑: 범위 내로 제한
            if (xi < 0) xi = 0;
            if (xi > 1.0) xi = 1.0;
        }
        // 3. 양자화: [0, 1] -> [0, 255]
        Codec8bit::encode_component(xi, code, i);
        // 실제로는: code[i] = (int)(255 * xi)
    }
}
```

### 4.3 양자화 수학적 표현

원본 값 `x[i]`에 대해:

**인코딩:**
```
normalized = (x[i] - vmin[i]) / vdiff[i]    // [0, 1] 범위로 정규화
normalized = clamp(normalized, 0, 1)         // 범위 제한
code[i] = floor(255 * normalized)            // 8비트 정수로 변환
```

**디코딩:**
```
normalized = (code[i] + 0.5) / 255.0         // 중앙값으로 복원
x'[i] = vmin[i] + normalized * vdiff[i]      // 원래 스케일로 복원
```

### 4.4 중앙값 보정 (+0.5)의 의미

디코딩 시 `+0.5`를 더하는 이유:
- 양자화 구간의 중앙값으로 복원하여 평균 오차 최소화
- 예: code=100일 때, 실제 범위는 [100/255, 101/255]
- 중앙값 (100 + 0.5)/255 ≈ 0.3941로 복원

---

## 5. 코드 크기 계산

```cpp
void ScalarQuantizer::set_derived_sizes() {
    switch (qtype) {
        case QT_8bit:
            code_size = d;    // d차원 * 1바이트 = d 바이트
            bits = 8;
            break;
    }
}
```

**예시:** 128차원 벡터
- 원본: 128 * 4 = 512 바이트 (float32)
- QT_8bit: 128 * 1 = 128 바이트
- 압축률: 4배

---

## 6. SIMD 최적화

### 6.1 AVX2 최적화 (8개 성분 동시 처리)

```cpp
static __m256 decode_8_components(const uint8_t* code, int i) {
    const uint64_t c8 = *(uint64_t*)(code + i);
    const __m128i i8 = _mm_set1_epi64x(c8);
    const __m256i i32 = _mm256_cvtepu8_epi32(i8);
    const __m256 f8 = _mm256_cvtepi32_ps(i32);
    const __m256 half_one_255 = _mm256_set1_ps(0.5f / 255.f);
    const __m256 one_255 = _mm256_set1_ps(1.f / 255.f);
    return _mm256_fmadd_ps(f8, one_255, half_one_255);
}
```

### 6.2 AVX512 최적화 (16개 성분 동시 처리)

```cpp
static __m512 decode_16_components(const uint8_t* code, int i) {
    const __m128i c16 = _mm_loadu_si128((__m128i*)(code + i));
    const __m512i i32 = _mm512_cvtepu8_epi32(c16);
    const __m512 f16 = _mm512_cvtepi32_ps(i32);
    const __m512 half_one_255 = _mm512_set1_ps(0.5f / 255.f);
    const __m512 one_255 = _mm512_set1_ps(1.f / 255.f);
    return _mm512_fmadd_ps(f16, one_255, half_one_255);
}
```

---

## 7. 거리 계산

ScalarQuantizer는 L2 거리와 Inner Product 두 가지 메트릭을 지원합니다.

```cpp
SQDistanceComputer* ScalarQuantizer::get_distance_computer(MetricType metric) const {
    if (metric == METRIC_L2) {
        return select_distance_computer<SimilarityL2<SIMDWIDTH>>(qtype, d, trained);
    } else {
        return select_distance_computer<SimilarityIP<SIMDWIDTH>>(qtype, d, trained);
    }
}
```

---

## 8. 사용 예시

```python
import faiss
import numpy as np

d = 128  # 차원
n = 10000  # 벡터 수

# 랜덤 데이터 생성
xb = np.random.random((n, d)).astype('float32')

# QT_8bit ScalarQuantizer 인덱스 생성
index = faiss.IndexScalarQuantizer(d, faiss.ScalarQuantizer.QT_8bit)

# 학습 및 추가
index.train(xb)  # vmin, vdiff 학습
index.add(xb)    # 양자화하여 저장

# 검색
k = 5
xq = np.random.random((1, d)).astype('float32')
D, I = index.search(xq, k)
```

---

## 9. 요약

| 항목 | QT_8bit |
|------|---------|
| 비트 수 | 8비트 (1바이트) per dimension |
| 스케일링 | Non-uniform (차원별 개별 범위) |
| 학습 데이터 | trained 벡터 크기 = 2 * d |
| 인코딩 공식 | `code = floor(255 * (x - vmin) / vdiff)` |
| 디코딩 공식 | `x' = vmin + ((code + 0.5) / 255) * vdiff` |
| 압축률 | 4배 (float32 대비) |
| SIMD 지원 | AVX2 (8개), AVX512 (16개), NEON (8개) |

---

## 10. 참고 코드 위치

- **train 메서드**: `faiss/impl/ScalarQuantizer.cpp:2016`
- **train_NonUniform**: `faiss/impl/ScalarQuantizer.cpp:1092`
- **Codec8bit**: `faiss/impl/ScalarQuantizer.cpp:78`
- **QuantizerTemplate (NON_UNIFORM)**: `faiss/impl/ScalarQuantizer.cpp:474`
- **encode_vector**: `faiss/impl/ScalarQuantizer.cpp:483`
- **decode_vector**: `faiss/impl/ScalarQuantizer.cpp:499`

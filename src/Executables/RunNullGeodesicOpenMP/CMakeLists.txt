# Distributed under the MIT License.
# See LICENSE.txt for details.

# 1. 定義執行檔名稱
set(EXECUTABLE RunNullGeodesicOpenMP)

# 2. 定義源文件列表
set(EXECUTABLE_SOURCES
  RunNullGeodesicOpenMP.cpp
)

# 3. 加入執行檔編譯目標
add_spectre_executable(
  ${EXECUTABLE}
  ${EXECUTABLE_SOURCES}
)

# 4. 關閉預先編譯標頭檔 (PCH)，避免與全域無 OpenMP 的 PCH 發生衝突
set_target_properties(
  ${EXECUTABLE}
  PROPERTIES DISABLE_PRECOMPILE_HEADERS ON
)

# 5. 在此處明確要求 CMake 在這個資料夾作用域內尋找 OpenMP
find_package(OpenMP REQUIRED COMPONENTS CXX)

# 6. 連結所需的函式庫
target_link_libraries(
  ${EXECUTABLE}
  PRIVATE
  # 物理與演化
  GeneralRelativity
  GeneralRelativitySolutions
  Evolution
  # 數值核心
  CoordinateMaps
  DataStructures
  Domain
  DomainCreators
  OdeIntegration
  Spectral
  MathFunctions
  # 框架基礎設施
  IO
  H5
  Informer
  Parallel
  Options
  Serialization
  Time
  Utilities
  OpenMP::OpenMP_CXX
)

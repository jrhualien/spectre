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

# 4. 連結所需的函式庫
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
)

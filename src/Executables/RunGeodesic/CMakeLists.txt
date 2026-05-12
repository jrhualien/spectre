# Distributed under the MIT License.
# See LICENSE.txt for details.

# 1. 定義執行檔名稱
set(EXECUTABLE RunGeodesic)

# 2. 定義源文件列表
set(EXECUTABLE_SOURCES
  RunGeodesic.cpp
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

  # --- 1. 核心物理實體 (這組最可能包含 KerrSchild 的機器碼) ---
  GeneralRelativity
  GeneralRelativitySolutions
  Evolution
  CurvedScalarWave

  # --- 2. 基礎設施 (範例中 LIBS_TO_LINK 的部分) ---
  IO
  H5
  Informer
  Parallel
  Options
  Serialization
  Utilities
  DataStructures
  Time

  # --- 3. 數值與座標 (你代碼中需要的) ---
  CoordinateMaps
  DataStructures
  Domain
  DomainCreators
  OdeIntegration
  Spectral
  MathFunctions
)

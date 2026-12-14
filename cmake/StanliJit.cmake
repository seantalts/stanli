# Build and symbol-isolate the Rust Cranelift JIT crate (rust/stanli_jit).
# Kept in its own file so CI's cargo-target-v2 cache key can hash it alongside
# rust/stanli_jit/** and cmake/StanliJitCoffArchive.cmake without busting on
# unrelated CMakeLists.txt edits.

set(_stanli_jit_dir ${CMAKE_CURRENT_SOURCE_DIR}/rust/stanli_jit)
# Empty builds for the host. macOS cross builds pick the triple from
# CMAKE_OSX_ARCHITECTURES so the Rust objects match the C++ ones.
set(STANLI_RUST_TARGET "" CACHE STRING
    "Rust target triple for the JIT crate (empty: the host)")
set(_stanli_rust_target "${STANLI_RUST_TARGET}")
list(LENGTH CMAKE_OSX_ARCHITECTURES _stanli_osx_arch_count)
if(_stanli_osx_arch_count GREATER 1)
  message(FATAL_ERROR "STANLI_ENABLE_JIT does not support universal builds "
                      "(CMAKE_OSX_ARCHITECTURES=${CMAKE_OSX_ARCHITECTURES}); "
                      "build each architecture separately")
endif()
if(NOT _stanli_rust_target AND APPLE)
  if(CMAKE_OSX_ARCHITECTURES STREQUAL "x86_64")
    set(_stanli_rust_target x86_64-apple-darwin)
  elseif(CMAKE_OSX_ARCHITECTURES STREQUAL "arm64")
    set(_stanli_rust_target aarch64-apple-darwin)
  endif()
endif()
if(NOT _stanli_rust_target AND WIN32)
  if(NOT _stanli_jit_win_target)
    message(FATAL_ERROR "STANLI_ENABLE_JIT has no default Rust target for "
      "${CMAKE_SYSTEM_PROCESSOR} on Windows. Set STANLI_RUST_TARGET or "
      "configure with -DSTANLI_ENABLE_JIT=OFF.")
  endif()
  set(_stanli_rust_target ${_stanli_jit_win_target})
endif()
set(_stanli_jit_cargo_dir ${CMAKE_BINARY_DIR}/rust)
set(_stanli_jit_args build --release --locked
    --manifest-path ${_stanli_jit_dir}/Cargo.toml
    --target-dir ${_stanli_jit_cargo_dir})
if(_stanli_rust_target)
  list(APPEND _stanli_jit_args --target ${_stanli_rust_target})
  set(_stanli_jit_out ${_stanli_jit_cargo_dir}/${_stanli_rust_target}/release)
else()
  set(_stanli_jit_out ${_stanli_jit_cargo_dir}/release)
endif()
set(_stanli_jit_lib
    ${_stanli_jit_out}/${CMAKE_STATIC_LIBRARY_PREFIX}stanli_jit${CMAKE_STATIC_LIBRARY_SUFFIX})
# Without the deployment target, the Rust objects would claim a newer
# macOS than the C++ objects that they are linked with. Cargo's [env]
# passes it to rustc; a `cmake -E env` wrapper would also work, but it
# closes make's jobserver descriptors before cargo starts.
set(_stanli_jit_config)
if(APPLE AND CMAKE_OSX_DEPLOYMENT_TARGET)
  set(_stanli_jit_config --config
      "env.MACOSX_DEPLOYMENT_TARGET=\"${CMAKE_OSX_DEPLOYMENT_TARGET}\"")
endif()
# Let cargo share make's job slots (CMake 3.28+).
set(_stanli_jit_jobserver)
if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.28)
  set(_stanli_jit_jobserver JOB_SERVER_AWARE TRUE)
endif()
# Prelink the Rust archive into one object in which only the ten
# stanli_jit_* entry points of stanli_jit.h and stanli_jit_exec.h stay
# global (on Windows, keep the archive and rename every other global
# symbol; see below). Rust's archive carries its own copies of C
# runtime helpers (compiler_builtins: __muldc3, __divdc3, ...). Linked
# as-is, it comes before compiler-rt/libgcc on the link line, so the C++
# runtime's complex arithmetic would silently switch to Rust's helpers.
# Measured on macOS arm64: without this step libstanli.dylib defined
# Rust's ___muldc3 in place of libSystem's.
set(_stanli_jit_api compile code_free version available exec_install
    exec_run exec_entry exec_current exec_free process_token)
set(_stanli_jit_object ${_stanli_jit_out}/stanli_jit_prelinked.o)
set(_stanli_jit_final ${_stanli_jit_cargo_dir}/${CMAKE_STATIC_LIBRARY_PREFIX}stanli_jit_prelinked${CMAKE_STATIC_LIBRARY_SUFFIX})
set(_stanli_jit_prelink ${CMAKE_C_COMPILER} -r -nostdlib)
if(APPLE)
  set(_stanli_jit_exports ${_stanli_jit_cargo_dir}/stanli_jit_exports.txt)
  set(_stanli_jit_list "")
  foreach(_f IN LISTS _stanli_jit_api)
    string(APPEND _stanli_jit_list "_stanli_jit_${_f}\n")
    list(APPEND _stanli_jit_prelink "-Wl,-u,_stanli_jit_${_f}")
  endforeach()
  file(WRITE ${_stanli_jit_exports} "${_stanli_jit_list}")
  if(CMAKE_OSX_ARCHITECTURES)
    list(APPEND _stanli_jit_prelink -arch ${CMAKE_OSX_ARCHITECTURES})
  endif()
  if(CMAKE_OSX_DEPLOYMENT_TARGET)
    # Otherwise the driver stamps the object with the build machine's OS.
    list(APPEND _stanli_jit_prelink
         -mmacosx-version-min=${CMAKE_OSX_DEPLOYMENT_TARGET})
  endif()
  # ld64 -r makes the symbols missing from the list static.
  list(APPEND _stanli_jit_prelink
       -Wl,-exported_symbols_list,${_stanli_jit_exports}
       -o ${_stanli_jit_object} ${_stanli_jit_lib})
  set(_stanli_jit_localize)
else()
  foreach(_f IN LISTS _stanli_jit_api)
    list(APPEND _stanli_jit_prelink "-Wl,-u,stanli_jit_${_f}")
  endforeach()
  list(APPEND _stanli_jit_prelink -o ${_stanli_jit_object} ${_stanli_jit_lib})
  if(NOT CMAKE_OBJCOPY)
    message(FATAL_ERROR "STANLI_ENABLE_JIT needs objcopy (CMAKE_OBJCOPY)")
  endif()
  set(_stanli_jit_keep)
  foreach(_f IN LISTS _stanli_jit_api)
    list(APPEND _stanli_jit_keep "--keep-global-symbol=stanli_jit_${_f}")
  endforeach()
  set(_stanli_jit_localize COMMAND ${CMAKE_OBJCOPY} ${_stanli_jit_keep}
      ${_stanli_jit_object})
endif()
set(_stanli_jit_isolate
    COMMAND ${_stanli_jit_prelink}
    ${_stanli_jit_localize}
    COMMAND ${CMAKE_COMMAND} -E rm -f ${_stanli_jit_final}
    COMMAND ${CMAKE_AR} qc ${_stanli_jit_final} ${_stanli_jit_object}
    COMMAND ${CMAKE_RANLIB} ${_stanli_jit_final})
set(_stanli_jit_isolate_deps
    ${CMAKE_CURRENT_SOURCE_DIR}/cmake/StanliJit.cmake)
if(WIN32)
  # GNU ld's relocatable link is not usable for COFF, so Windows renames
  # the archive's other global symbols instead
  # (cmake/StanliJitCoffArchive.cmake has the reasons and the steps).
  foreach(_tool NM OBJDUMP OBJCOPY)
    if(NOT CMAKE_${_tool})
      message(FATAL_ERROR "STANLI_ENABLE_JIT needs CMAKE_${_tool}")
    endif()
  endforeach()
  list(TRANSFORM _stanli_jit_api PREPEND stanli_jit_
       OUTPUT_VARIABLE _stanli_jit_api_names)
  list(JOIN _stanli_jit_api_names "," _stanli_jit_api_names)
  set(_stanli_jit_coff_script
      ${CMAKE_CURRENT_SOURCE_DIR}/cmake/StanliJitCoffArchive.cmake)
  list(APPEND _stanli_jit_isolate_deps ${_stanli_jit_coff_script})
  set(_stanli_jit_isolate COMMAND ${CMAKE_COMMAND}
      -DSTANLI_NM=${CMAKE_NM} -DSTANLI_OBJDUMP=${CMAKE_OBJDUMP}
      -DSTANLI_OBJCOPY=${CMAKE_OBJCOPY} -DSTANLI_AR=${CMAKE_AR}
      -DSTANLI_RANLIB=${CMAKE_RANLIB} -DSTANLI_IN=${_stanli_jit_lib}
      -DSTANLI_OUT=${_stanli_jit_final} -DSTANLI_WORK=${_stanli_jit_out}
      -DSTANLI_API=${_stanli_jit_api_names}
      -P ${_stanli_jit_coff_script})
endif()
file(GLOB_RECURSE _stanli_jit_sources CONFIGURE_DEPENDS
     ${_stanli_jit_dir}/src/*.rs)
# The crate reads the runtime's stanli_jit.h at build time (src/header.rs).
file(GLOB _stanli_jit_headers CONFIGURE_DEPENDS
     ${_stanli_jit_dir}/include/*.h)
list(APPEND _stanli_jit_headers
     ${CMAKE_CURRENT_SOURCE_DIR}/runtime/include/stanli/stanli_jit.h)
add_custom_command(
  OUTPUT ${_stanli_jit_final}
  COMMAND ${STANLI_CARGO} ${_stanli_jit_config} ${_stanli_jit_args}
  ${_stanli_jit_isolate}
  DEPENDS ${_stanli_jit_sources} ${_stanli_jit_headers}
          ${_stanli_jit_dir}/Cargo.toml ${_stanli_jit_dir}/Cargo.lock
          ${_stanli_jit_isolate_deps}
  COMMENT "Building the Cranelift JIT (rust/stanli_jit) with cargo"
  ${_stanli_jit_jobserver}
  VERBATIM)
add_custom_target(stanli_jit_cargo DEPENDS ${_stanli_jit_final})
add_library(stanli_jit STATIC IMPORTED GLOBAL)
# The native libraries that the prelinked object still needs. macOS needs
# only libSystem, which every link has; cargo's native-static-libs list
# adds iconv, which the prelinked object does not reference. Linux
# unwinding comes from the C++ runtime's libgcc_eh, which stanli_shared
# already links statically. The Windows list is the MinGW import
# libraries for the functions that the archive leaves undefined
# (`nm -u`) and the default libraries lack: bcryptprimitives has
# ProcessPrng, synchronization has WaitOnAddress, and ntdll has
# NtWriteFile and the Rtl unwind calls. Rust's native-static-libs adds
# userenv, ws2_32 and dbghelp, which the object does not reference.
if(APPLE)
  set(_stanli_jit_native)
elseif(WIN32)
  set(_stanli_jit_native bcryptprimitives synchronization ntdll)
else()
  set(_stanli_jit_native dl pthread m)
endif()
set_target_properties(stanli_jit PROPERTIES
  IMPORTED_LOCATION ${_stanli_jit_final}
  INTERFACE_INCLUDE_DIRECTORIES "${_stanli_jit_dir}/include"
  INTERFACE_LINK_LIBRARIES "${_stanli_jit_native}")
add_dependencies(stanli_jit stanli_jit_cargo)
message(STATUS "STANLI_ENABLE_JIT: ON (${STANLI_CARGO})")

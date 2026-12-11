# Make the Windows (COFF) copy of the Rust archive that the runtime links:
# every global symbol that the archive defines, except the stanli_jit_* API,
# gets a private name.
#
#   cmake -DSTANLI_NM=... -DSTANLI_OBJDUMP=... -DSTANLI_OBJCOPY=...
#         -DSTANLI_AR=... -DSTANLI_RANLIB=... -DSTANLI_IN=libstanli_jit.a
#         -DSTANLI_OUT=libstanli_jit_prelinked.a -DSTANLI_WORK=<directory>
#         -DSTANLI_API=stanli_jit_compile,stanli_jit_version,...
#         -P StanliJitCoffArchive.cmake
#
# ELF and Mach-O builds get the same isolation from a relocatable link
# (`cc -r`) that leaves only the API global. GNU ld's relocatable link is
# not usable for COFF (binutils 2.47, MSYS2 UCRT64, Rust 1.100):
#
# - The unwind table (.pdata) of the output holds each function's offset in
#   its input section rather than in the merged .text, so the final image
#   has wrong function ranges. The exception that a Rust panic raises then
#   finds no handler, and the process ends instead of stanli_jit_compile
#   returning STANLI_JIT_ERR_INTERNAL.
# - Rust's objects carry LLVM bitcode in .llvmbc, marked for the linker to
#   drop. The output keeps the section without the mark, and the final link
#   places it below the image base; Windows refuses to load that image.
# - The archive's DLL import stubs (below) are concatenated, and the final
#   import table has a DLL without its functions.
#
# Renaming needs no relocatable link. A renamed symbol cannot take the place
# of a C runtime helper such as __muldc3 (Rust's compiler_builtins defines
# its own), and it matches no stanli_* export pattern.
#
# Import stubs: Rust's standard library imports some system functions with
# raw-dylib (ProcessPrng from bcryptprimitives.dll, for one), and rustc puts
# the stubs into the archive as members whose sections are .idata$2,
# .idata$4, ... . They define __imp_ symbols, which must keep their names.
# This script removes those members instead, and the final link takes the
# functions from MinGW's import libraries (the JIT target's
# INTERFACE_LINK_LIBRARIES). A function that those libraries lack is then a
# link error.
foreach(_v STANLI_NM STANLI_OBJDUMP STANLI_OBJCOPY STANLI_AR STANLI_RANLIB
           STANLI_IN STANLI_OUT STANLI_WORK STANLI_API)
  if(NOT ${_v})
    message(FATAL_ERROR "StanliJitCoffArchive.cmake needs -D${_v}=...")
  endif()
endforeach()

function(_run out)
  execute_process(COMMAND ${ARGN} OUTPUT_VARIABLE _stdout
                  ERROR_VARIABLE _stderr RESULT_VARIABLE _rc)
  if(NOT _rc EQUAL 0)
    string(REPLACE ";" " " _command "${ARGN}")
    message(FATAL_ERROR "${_command} failed (${_rc}): ${_stderr}")
  endif()
  # Brackets and semicolons would break CMake's list handling below. No
  # symbol or member name that this script acts on contains them.
  string(REGEX REPLACE "[][;]" "?" _stdout "${_stdout}")
  string(REPLACE "\r" "" _stdout "${_stdout}")
  string(REPLACE "\n" ";" _stdout "${_stdout}")
  set(${out} "${_stdout}" PARENT_SCOPE)
endfunction()

file(MAKE_DIRECTORY ${STANLI_WORK})
set(_trimmed ${STANLI_WORK}/stanli_jit_noimports.a)
set(_map ${STANLI_WORK}/stanli_jit_rename.txt)

# 1. Drop the import stub members. objdump prints
#    "<member>:     file format <format>" before each member's sections.
_run(_lines ${STANLI_OBJDUMP} -h ${STANLI_IN})
set(_member "")
set(_stubs)
foreach(_line IN LISTS _lines)
  if(_line MATCHES "^(.+): +file format ")
    set(_member "${CMAKE_MATCH_1}")
  elseif(_member AND _line MATCHES "^ +[0-9]+ +\\.idata\\$")
    list(APPEND _stubs "${_member}")
  endif()
endforeach()
list(REMOVE_DUPLICATES _stubs)
file(COPY_FILE ${STANLI_IN} ${_trimmed})
if(_stubs)
  _run(_ignored ${STANLI_AR} d ${_trimmed} ${_stubs})
endif()

# 2. Give every other defined global symbol a private name. nm prints
#    "<address> <type> <name>" for each.
string(REPLACE "," ";" _api "${STANLI_API}")
_run(_lines ${STANLI_NM} -g --defined-only ${_trimmed})
set(_names)
foreach(_line IN LISTS _lines)
  if(_line MATCHES "^[0-9a-fA-F]+ +[A-Za-z] +([^ ]+)$")
    list(APPEND _names "${CMAKE_MATCH_1}")
  endif()
endforeach()
list(REMOVE_DUPLICATES _names)
set(_text "")
set(_kept)
foreach(_name IN LISTS _names)
  if(_name IN_LIST _api)
    list(APPEND _kept "${_name}")
  else()
    string(APPEND _text "${_name} __stanli_jit_rs_${_name}\n")
  endif()
endforeach()
list(SORT _api)
list(SORT _kept)
if(NOT _kept STREQUAL _api)
  message(FATAL_ERROR "${STANLI_IN} defines the API functions [${_kept}], "
    "not [${_api}]. Update _stanli_jit_api in CMakeLists.txt.")
endif()
file(WRITE ${_map} "${_text}")

# 3. Rename, and drop the bitcode: nothing reads it after cargo's own LTO.
file(REMOVE ${STANLI_OUT})
_run(_ignored ${STANLI_OBJCOPY} --redefine-syms=${_map}
     --remove-section=.llvmbc --remove-section=.llvmcmd
     ${_trimmed} ${STANLI_OUT})
_run(_ignored ${STANLI_RANLIB} ${STANLI_OUT})

# 4. Check the result: the API is the only global name left.
_run(_lines ${STANLI_NM} -g --defined-only ${STANLI_OUT})
foreach(_line IN LISTS _lines)
  if(_line MATCHES "^[0-9a-fA-F]+ +[A-Za-z] +([^ ]+)$")
    set(_name "${CMAKE_MATCH_1}")
    if(NOT _name IN_LIST _api AND NOT _name MATCHES "^__stanli_jit_rs_")
      message(FATAL_ERROR "${STANLI_OUT} still defines ${_name}")
    endif()
  endif()
endforeach()
list(LENGTH _stubs _n_stubs)
list(LENGTH _names _n_names)
message(STATUS "stanli_jit: ${_n_names} global symbols, ${_n_stubs} import "
               "stub members removed")

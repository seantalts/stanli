// Optional Layer 2: shared constexpr lookup tables and polynomial constants
// for transcendental math emitters (veclift/math.hpp) and portable C++ lanes.
//
// Zero dependencies beyond <cstddef> and <cstdint>.
#ifndef VECLIFT_MATH_TABLES_HPP
#define VECLIFT_MATH_TABLES_HPP

#include <cstddef>
#include <cstdint>

namespace veclift {
namespace math_tables {

// IEEE-754 double rounding shift (1.5 * 2^52): adding kRoundShift to t with
// |t| < 2^51 rounds t to the nearest integer (ties to even).
inline constexpr double kRoundShift = 6755399441055744.0;
inline constexpr uint64_t kRoundShiftBits = 0x4338000000000000ULL;

// 2^(i/128) for i = 0..127 as a double s (sbits: its bits minus i << 45)
// and the rounding error of s relative to it (tail).
struct ExpTabEntry {
  double tail;
  uint64_t sbits;
};
static_assert(sizeof(ExpTabEntry) == 16, "ExpTabEntry must be 16 bytes");
static_assert(offsetof(ExpTabEntry, tail) == 0,
              "ExpTabEntry::tail must be at offset 0");
static_assert(offsetof(ExpTabEntry, sbits) == 8,
              "ExpTabEntry::sbits must be at offset 8");

alignas(64) inline constexpr ExpTabEntry kExpTab[128] = {
    {0.0, 0x3ff0000000000000ULL},
    {0x1.b3b4f1a88bf6ep-54, 0x3feff63da9fb3335ULL},
    {-0x1.160139cd8dc5dp-56, 0x3fefec9a3e778061ULL},
    {-0x1.05e7a108766d1p-54, 0x3fefe315e86e7f85ULL},
    {0x1.cd2523567f613p-55, 0x3fefd9b0d3158574ULL},
    {-0x1.bce8023f98efap-55, 0x3fefd06b29ddf6deULL},
    {0x1.0f74e61e6c861p-57, 0x3fefc74518759bc8ULL},
    {0x1.0a3e45b33d399p-54, 0x3fefbe3ecac6f383ULL},
    {0x1.79aa65d837b6dp-54, 0x3fefb5586cf9890fULL},
    {0x1.eb51a92fdeffcp-55, 0x3fefac922b7247f7ULL},
    {0x1.ebe3d702f9cd1p-60, 0x3fefa3ec32d3d1a2ULL},
    {-0x1.a033489906e0bp-57, 0x3fef9b66affed31bULL},
    {-0x1.556522a2fbd0ep-54, 0x3fef9301d0125b51ULL},
    {-0x1.080ef8c4eea55p-58, 0x3fef8abdc06c31ccULL},
    {-0x1.1c923b9d5f416p-54, 0x3fef829aaea92de0ULL},
    {0x1.0d3e3e95c55afp-55, 0x3fef7a98c8a58e51ULL},
    {-0x1.01b15eaa59348p-55, 0x3fef72b83c7d517bULL},
    {-0x1.f1ff055de323dp-55, 0x3fef6af9388c8deaULL},
    {0x1.b898c3f1353bfp-55, 0x3fef635beb6fcb75ULL},
    {-0x1.6d99c7611eb26p-54, 0x3fef5be084045cd4ULL},
    {0x1.aecf73e3a2f60p-54, 0x3fef54873168b9aaULL},
    {-0x1.fe782cb86389dp-55, 0x3fef4d5022fcd91dULL},
    {0x1.a6f4144a6c38dp-55, 0x3fef463b88628cd6ULL},
    {0x1.07a05b0e4047dp-55, 0x3fef3f49917ddc96ULL},
    {0x1.68efde3a8a894p-54, 0x3fef387a6e756238ULL},
    {0x1.75e18f274487dp-55, 0x3fef31ce4fb2a63fULL},
    {0x1.0472b981fe7f2p-55, 0x3fef2b4565e27cddULL},
    {-0x1.6b87b3f71085ep-54, 0x3fef24dfe1f56381ULL},
    {0x1.2f7e16d09ab31p-55, 0x3fef1e9df51fdee1ULL},
    {-0x1.d219b1a6fbffap-60, 0x3fef187fd0dad990ULL},
    {0x1.b3782720c0ab4p-55, 0x3fef1285a6e4030bULL},
    {0x1.e149289cecb8fp-57, 0x3fef0cafa93e2f56ULL},
    {0x1.34d754db0abb6p-55, 0x3fef06fe0a31b715ULL},
    {0x1.64201e2ac744cp-55, 0x3fef0170fc4cd831ULL},
    {0x1.fdd395dd3f84ap-55, 0x3feefc08b26416ffULL},
    {-0x1.6a3803b8e5b04p-55, 0x3feef6c55f929ff1ULL},
    {-0x1.24aedcc4b5068p-54, 0x3feef1a7373aa9cbULL},
    {-0x1.907f81b512d8ep-54, 0x3feeecae6d05d866ULL},
    {-0x1.1d1e83e9436d2p-56, 0x3feee7db34e59ff7ULL},
    {-0x1.91919b3ce1b15p-54, 0x3feee32dc313a8e5ULL},
    {0x1.59f48a72a4c6dp-55, 0x3feedea64c123422ULL},
    {-0x1.312607a28698ap-54, 0x3feeda4504ac801cULL},
    {-0x1.8a78f4817895bp-58, 0x3feed60a21f72e2aULL},
    {-0x1.c2c9b67499a1bp-56, 0x3feed1f5d950a897ULL},
    {0x1.363ed60c2ac11p-59, 0x3feece086061892dULL},
    {0x1.666093b0664efp-54, 0x3feeca41ed1d0057ULL},
    {0x1.ecce1daa10379p-57, 0x3feec6a2b5c13cd0ULL},
    {0x1.3ff8e3f0f1230p-54, 0x3feec32af0d7d3deULL},
    {0x1.690cebb7aafb0p-56, 0x3feebfdad5362a27ULL},
    {0x1.31dbdeb54e077p-54, 0x3feebcb299fddd0dULL},
    {-0x1.f94340071a38ep-55, 0x3feeb9b2769d2ca7ULL},
    {-0x1.7deccdc93a349p-55, 0x3feeb6daa2cf6642ULL},
    {-0x1.8dec6bd0f385fp-56, 0x3feeb42b569d4f82ULL},
    {-0x1.61246ec7b5cf6p-55, 0x3feeb1a4ca5d920fULL},
    {0x1.3350518fdd78ep-54, 0x3feeaf4736b527daULL},
    {0x1.b98b72f8a9b05p-56, 0x3feead12d497c7fdULL},
    {0x1.063e1e21c5409p-54, 0x3feeab07dd485429ULL},
    {0x1.4c7855019c6eap-60, 0x3feea9268a5946b7ULL},
    {0x1.432e62b64c035p-54, 0x3feea76f15ad2148ULL},
    {-0x1.ce44a6199769fp-55, 0x3feea5e1b976dc09ULL},
    {-0x1.c33c53bef4da8p-55, 0x3feea47eb03a5585ULL},
    {-0x1.45378892be9aep-55, 0x3feea34634ccc320ULL},
    {-0x1.3cedd78565858p-54, 0x3feea23882552225ULL},
    {0x1.710aa807e1964p-58, 0x3feea155d44ca973ULL},
    {-0x1.3b3efbf5e2228p-54, 0x3feea09e667f3bcdULL},
    {-0x1.a12ad8734b982p-57, 0x3feea012750bdabfULL},
    {-0x1.367efb86da9eep-57, 0x3fee9fb23c651a2fULL},
    {-0x1.0dc3d54e08851p-55, 0x3fee9f7df9519484ULL},
    {-0x1.81f647e5a3ecfp-56, 0x3fee9f75e8ec5f74ULL},
    {-0x1.6ee4ac08b7db0p-55, 0x3fee9f9a48a58174ULL},
    {-0x1.619321e55e68ap-55, 0x3fee9feb564267c9ULL},
    {0x1.09ccb5e09d4d3p-54, 0x3feea0694fde5d3fULL},
    {-0x1.b32dcb94da51dp-56, 0x3feea11473eb0187ULL},
    {0x1.4ecfd5467c06bp-54, 0x3feea1ed0130c132ULL},
    {0x1.5ebe1abd66c55p-57, 0x3feea2f336cf4e62ULL},
    {-0x1.8a1c52fb3cf42p-55, 0x3feea427543e1a12ULL},
    {-0x1.369b6f13b3734p-54, 0x3feea589994cce13ULL},
    {-0x1.05e843a19ff1ep-55, 0x3feea71a4623c7adULL},
    {-0x1.4d450d872576ep-54, 0x3feea8d99b4492edULL},
    {0x1.0ad675b0e8a00p-54, 0x3feeaac7d98a6699ULL},
    {0x1.db72fc1f0eab4p-55, 0x3feeace5422aa0dbULL},
    {-0x1.5b6609cc5e7ffp-57, 0x3feeaf3216b5448cULL},
    {0x1.bf68359f35f44p-56, 0x3feeb1ae99157736ULL},
    {-0x1.3091fa71e3d83p-54, 0x3feeb45b0b91ffc6ULL},
    {-0x1.da9b88b6c1e29p-58, 0x3feeb737b0cdc5e5ULL},
    {-0x1.c23f97c90b959p-57, 0x3feeba44cbc8520fULL},
    {-0x1.2434322f4f9aap-54, 0x3feebd829fde4e50ULL},
    {-0x1.5ca6cd7668e4bp-55, 0x3feec0f170ca07baULL},
    {0x1.1affc2b91ce27p-56, 0x3feec49182a3f090ULL},
    {0x1.dd235e10a73bbp-57, 0x3feec86319e32323ULL},
    {-0x1.7c50422622263p-55, 0x3feecc667b5de565ULL},
    {0x1.b1c86e3e231d5p-55, 0x3feed09bec4a2d33ULL},
    {-0x1.1bbd1d3bcbb15p-54, 0x3feed503b23e255dULL},
    {0x1.0cc319cee31d2p-54, 0x3feed99e1330b358ULL},
    {0x1.469846e735ab3p-55, 0x3feede6b5579fdbfULL},
    {-0x1.2dfcd978e9db4p-55, 0x3feee36bbfd3f37aULL},
    {0x1.c1a7792cb3387p-55, 0x3feee89f995ad3adULL},
    {-0x1.07b8f4ad1d9fap-54, 0x3feeee07298db666ULL},
    {-0x1.5c3d956dcaebap-58, 0x3feef3a2b84f15fbULL},
    {-0x1.0a40e3da6f640p-54, 0x3feef9728de5593aULL},
    {-0x1.8d6f438ad9334p-57, 0x3feeff76f2fb5e47ULL},
    {-0x1.1eee26b588a35p-54, 0x3fef05b030a1064aULL},
    {0x1.4ffd70a5fddcdp-56, 0x3fef0c1e904bc1d2ULL},
    {-0x1.1bdfbfa9298acp-54, 0x3fef12c25bd71e09ULL},
    {0x1.36eae30af0cb3p-56, 0x3fef199bdd85529cULL},
    {0x1.ee3325c9ffd94p-55, 0x3fef20ab5fffd07aULL},
    {0x1.4e08fd10959acp-55, 0x3fef27f12e57d14bULL},
    {0x1.3cdaf384e1a67p-57, 0x3fef2f6d9406e7b5ULL},
    {0x1.76b2c6c921968p-57, 0x3fef3720dcef9069ULL},
    {-0x1.08a1883ccb5d2p-55, 0x3fef3f0b555dc3faULL},
    {-0x1.fad5d3ffffa6fp-55, 0x3fef472d4a07897cULL},
    {-0x1.00dae3875a949p-54, 0x3fef4f87080d89f2ULL},
    {0x1.4a385a63d07a7p-56, 0x3fef5818dcfba487ULL},
    {-0x1.2919e2040220fp-55, 0x3fef60e316c98398ULL},
    {0x1.e5a50d5c192acp-55, 0x3fef69e603db3285ULL},
    {0x1.43a59ac016b4bp-55, 0x3fef7321f301b460ULL},
    {-0x1.2d52107b43e1fp-55, 0x3fef7c97337b9b5fULL},
    {-0x1.92ab93b470dc9p-55, 0x3fef864614f5a129ULL},
    {0x1.4b604603a88d3p-56, 0x3fef902ee78b3ff6ULL},
    {0x1.3c5ec519d7271p-55, 0x3fef9a51fbc74c83ULL},
    {-0x1.ff7128fd391f0p-55, 0x3fefa4afa2a490daULL},
    {-0x1.dae98e223747dp-55, 0x3fefaf482d8e67f1ULL},
    {0x1.ec3bc41aa2008p-55, 0x3fefba1bee615a27ULL},
    {0x1.42b94c3a9eb32p-55, 0x3fefc52b376bba97ULL},
    {0x1.a64a931d185eep-55, 0x3fefd0765b6e4540ULL},
    {-0x1.e37bae43be3edp-55, 0x3fefdbfdad9cbe14ULL},
    {0x1.7893b4d91cd9dp-56, 0x3fefe7c1819e90d8ULL},
    {0x1.305c14160cc89p-58, 0x3feff3c22b8f71f1ULL},
};

// 128-entry log table for division-free log / log1p:
// midpoint c_i = 1 + (i + 0.5)/128, inv_c = 1/c_i, (log_hi, log_lo) = log(c_i).
struct LogTabEntry {
  double inv_c;
  double log_hi;
  double log_lo;
};
static_assert(sizeof(LogTabEntry) == 24, "LogTabEntry must be 24 bytes");
static_assert(offsetof(LogTabEntry, inv_c) == 0,
              "LogTabEntry::inv_c must be at offset 0");
static_assert(offsetof(LogTabEntry, log_hi) == 8,
              "LogTabEntry::log_hi must be at offset 8");
static_assert(offsetof(LogTabEntry, log_lo) == 16,
              "LogTabEntry::log_lo must be at offset 16");

alignas(64) inline constexpr LogTabEntry kLogTab[128] = {
    {0x1.fe01fe01fe020p-1, 0x1.ff00aa2b10bc0p-9, 0x1.2821ad5a6d353p-63},
    {0x1.fa11caa01fa12p-1, 0x1.7dc475f810a77p-7, -0x1.16d7687d3df21p-62},
    {0x1.f6310aca0dbb5p-1, 0x1.3cea44346a575p-6, -0x1.0cb5a902b3a1cp-62},
    {0x1.f25f644230ab5p-1, 0x1.b9fc027af9198p-6, -0x1.0ae69229dc868p-64},
    {0x1.ee9c7f8458e02p-1, 0x1.1b0d98923d980p-5, -0x1.e9ae889bac481p-60},
    {0x1.eae807aba01ebp-1, 0x1.58a5bafc8e4d5p-5, -0x1.ce55c2b4e2b72p-59},
    {0x1.e741aa59750e4p-1, 0x1.95c830ec8e3ebp-5, 0x1.f5a0e80520bf2p-59},
    {0x1.e3a9179dc1a73p-1, 0x1.d276b8adb0b52p-5, 0x1.1e3c53257fd47p-61},
    {0x1.e01e01e01e01ep-1, 0x1.075983598e471p-4, 0x1.80da5333c45b8p-59},
    {0x1.dca01dca01dcap-1, 0x1.253f62f0a1417p-4, -0x1.c125963fc4cfdp-62},
    {0x1.d92f2231e7f8ap-1, 0x1.42edcbea646f0p-4, 0x1.ddd4f935996c9p-59},
    {0x1.d5cac807572b2p-1, 0x1.60658a93750c4p-4, -0x1.388458ec21b6ap-58},
    {0x1.d272ca3fc5b1ap-1, 0x1.7da766d7b12cdp-4, -0x1.eeedfcdd94131p-58},
    {0x1.cf26e5c44bfc6p-1, 0x1.9ab42462033adp-4, -0x1.2099e1c184e8ep-59},
    {0x1.cbe6d9601cbe7p-1, 0x1.b78c82bb0eda1p-4, 0x1.0878cf0327e21p-61},
    {0x1.c8b265afb8a42p-1, 0x1.d4313d66cb35dp-4, 0x1.790dd951d90fap-58},
    {0x1.c5894d10d4986p-1, 0x1.f0a30c01162a6p-4, 0x1.85f325c5bbacdp-58},
    {0x1.c26b5392ea01cp-1, 0x1.0671512ca596ep-3, 0x1.50c647eb86499p-58},
    {0x1.bf583ee868d8bp-1, 0x1.14785846742acp-3, 0x1.a28813e3a7f07p-57},
    {0x1.bc4fd65883e7bp-1, 0x1.2266f190a5acbp-3, 0x1.f547bf1809e88p-57},
    {0x1.b951e2b18ff23p-1, 0x1.303d718e47fd3p-3, -0x1.6b9c7d96091fap-63},
    {0x1.b65e2e3beee05p-1, 0x1.3dfc2b0ecc62ap-3, -0x1.ab3a8e7d81017p-58},
    {0x1.b37484ad806cep-1, 0x1.4ba36f39a55e5p-3, 0x1.68981bcc36756p-57},
    {0x1.b094b31d922a4p-1, 0x1.59338d9982086p-3, -0x1.65d22aa8ad7cfp-58},
    {0x1.adbe87f94905ep-1, 0x1.66acd4272ad51p-3, -0x1.0900e4e1ea8b2p-58},
    {0x1.aaf1d2f87ebfdp-1, 0x1.740f8f54037a5p-3, -0x1.b264062a84cdbp-58},
    {0x1.a82e65130e159p-1, 0x1.815c0a14357ebp-3, -0x1.4be48073a0564p-58},
    {0x1.a574107688a4ap-1, 0x1.8e928de886d41p-3, -0x1.569d851a56770p-57},
    {0x1.a2c2a87c51ca0p-1, 0x1.9bb362e7dfb83p-3, 0x1.575e31f003e0cp-57},
    {0x1.a01a01a01a01ap-1, 0x1.a8becfc882f19p-3, -0x1.e8c37918c39ebp-58},
    {0x1.9d79f176b682dp-1, 0x1.b5b519e8fb5a4p-3, 0x1.ba27fdc19e1a0p-57},
    {0x1.9ae24ea5510dap-1, 0x1.c2968558c18c1p-3, -0x1.73dee38a3fb6bp-57},
    {0x1.9852f0d8ec0ffp-1, 0x1.cf6354e09c5dcp-3, 0x1.239a07d55b695p-57},
    {0x1.95cbb0be377aep-1, 0x1.dc1bca0abec7dp-3, 0x1.834c51998b6fcp-57},
    {0x1.934c67f9b2ce6p-1, 0x1.e8c0252aa5a60p-3, -0x1.6e03a39bfc89bp-59},
    {0x1.90d4f120190d5p-1, 0x1.f550a564b7b37p-3, 0x1.c5f6dfd018c37p-61},
    {0x1.8e6527af1373fp-1, 0x1.00e6c45ad501dp-2, -0x1.cb9568ff6feadp-57},
    {0x1.8bfce8062ff3ap-1, 0x1.071b85fcd590dp-2, 0x1.d1707f97bde80p-58},
    {0x1.899c0f601899cp-1, 0x1.0d46b579ab74bp-2, 0x1.03ec81c3cbd92p-57},
    {0x1.87427bcc092b9p-1, 0x1.136870293a8b0p-2, 0x1.7b66298edd24ap-56},
    {0x1.84f00c2780614p-1, 0x1.1980d2dd4236fp-2, 0x1.9d3d1b0e4d147p-56},
    {0x1.82a4a0182a4a0p-1, 0x1.1f8ff9e48a2f3p-2, -0x1.c9fdf9a0c4b07p-56},
    {0x1.8060180601806p-1, 0x1.2596010df763ap-2, -0x1.0f76c57075e9ep-58},
    {0x1.7e225515a4f1dp-1, 0x1.2b9303ab89d25p-2, -0x1.896b5fd852ad4p-56},
    {0x1.7beb3922e017cp-1, 0x1.31871c9544185p-2, -0x1.51acc4c09b379p-60},
    {0x1.79baa6bb6398bp-1, 0x1.3772662bfd85bp-2, -0x1.b5629d8117de7p-59},
    {0x1.77908119ac60dp-1, 0x1.3d54fa5c1f710p-2, -0x1.e3265c6a1c98dp-56},
    {0x1.756cac201756dp-1, 0x1.432ef2a04e814p-2, -0x1.29931715ac903p-56},
    {0x1.734f0c541fe8dp-1, 0x1.49006804009d1p-2, -0x1.9ffc341f177dcp-57},
    {0x1.713786d9c7c09p-1, 0x1.4ec973260026ap-2, -0x1.42a87d977dc5ep-56},
    {0x1.6f26016f26017p-1, 0x1.548a2c3add263p-2, -0x1.819cf7e308ddbp-57},
    {0x1.6d1a62681c861p-1, 0x1.5a42ab0f4cfe2p-2, -0x1.8ebcb7dee9a3dp-56},
    {0x1.6b1490aa31a3dp-1, 0x1.5ff3070a793d4p-2, -0x1.bc60efafc6f6ep-57},
    {0x1.691473a88d0c0p-1, 0x1.659b57303e1f3p-2, -0x1.f893d41c411f1p-56},
    {0x1.6719f3601671ap-1, 0x1.6b3bb2235943ep-2, -0x1.da856ccd987b3p-56},
    {0x1.6524f853b4aa3p-1, 0x1.70d42e2789236p-2, -0x1.52cc811d78d59p-57},
    {0x1.63356b88ac0dep-1, 0x1.7664e1239dbcfp-2, -0x1.f6d5d64f5daf8p-57},
    {0x1.614b36831ae94p-1, 0x1.7bede0a37afc0p-2, -0x1.8783cb9801a5cp-56},
    {0x1.5f66434292dfcp-1, 0x1.816f41da0d496p-2, -0x1.2923ca04b701cp-56},
    {0x1.5d867c3ece2a5p-1, 0x1.86e919a330ba0p-2, 0x1.3f9b16feb7dd8p-59},
    {0x1.5babcc647fa91p-1, 0x1.8c5b7c858b48bp-2, -0x1.e0ab4fdfa0595p-56},
    {0x1.59d61f123ccaap-1, 0x1.91c67eb45a83ep-2, -0x1.e0e0ae234ae11p-56},
    {0x1.5805601580560p-1, 0x1.972a341135158p-2, 0x1.a5c09d24b70d9p-56},
    {0x1.56397ba7c52e2p-1, 0x1.9c86b02dc0863p-2, -0x1.917eeb69dd421p-56},
    {0x1.54725e6bb82fep-1, 0x1.a1dc064d5b995p-2, 0x1.90128698ba0b8p-56},
    {0x1.52aff56a8054bp-1, 0x1.a72a4966bd9eap-2, 0x1.6a76b1a7d87c3p-58},
    {0x1.50f22e111c4c5p-1, 0x1.ac718c258b0e4p-2, 0x1.8163d6f46f714p-59},
    {0x1.4f38f62dd4c9bp-1, 0x1.b1b1e0ebdfc5bp-2, 0x1.a4479608a2c55p-56},
    {0x1.4d843bedc2c4cp-1, 0x1.b6eb59d3cf35ep-2, -0x1.8adbccd326a3cp-56},
    {0x1.4bd3edda68fe1p-1, 0x1.bc1e08b0dad0ap-2, 0x1.09e8707055996p-56},
    {0x1.4a27fad76014ap-1, 0x1.c149ff115f027p-2, -0x1.4cbcb90c06305p-56},
    {0x1.4880522014880p-1, 0x1.c66f4e3ff6ff8p-2, -0x1.82947258b688bp-58},
    {0x1.46dce34596066p-1, 0x1.cb8e0744d7acap-2, -0x1.48879a214a2afp-61},
    {0x1.453d9e2c776cap-1, 0x1.d0a63ae721e64p-2, 0x1.2acce112c40f2p-57},
    {0x1.43a2730abee4dp-1, 0x1.d5b7f9ae2c684p-2, -0x1.a7be7f84ac06ap-57},
    {0x1.420b5265e5951p-1, 0x1.dac353e2c5954p-2, 0x1.18734b81a1bf8p-57},
    {0x1.40782d10e6566p-1, 0x1.dfc859906d5b5p-2, 0x1.01e1399f96398p-56},
    {0x1.3ee8f42a5af07p-1, 0x1.e4c71a8687704p-2, 0x1.667923e1f5a8ep-57},
    {0x1.3d5d991aa75c6p-1, 0x1.e9bfa659861f5p-2, 0x1.91bafc7dbe130p-56},
    {0x1.3bd60d9232955p-1, 0x1.eeb20c640ddf4p-2, 0x1.ac371d7c8f7f5p-57},
    {0x1.3a524387ac822p-1, 0x1.f39e5bc811e5cp-2, -0x1.97fc777bb19e5p-57},
    {0x1.38d22d366088ep-1, 0x1.f884a36fe9ec2p-2, 0x1.6315c9e010800p-57},
    {0x1.3755bd1c945eep-1, 0x1.fd64f20f61572p-2, -0x1.adb0ac2cead1bp-57},
    {0x1.35dce5f9f2af8p-1, 0x1.011fab125ff8ap-1, 0x1.810dd40845ddep-57},
    {0x1.34679ace01346p-1, 0x1.0389eefce633bp-1, 0x1.e155c53483748p-56},
    {0x1.32f5ced6a1dfap-1, 0x1.05f14bd26459cp-1, 0x1.535b8ee4f9efep-58},
    {0x1.3187758e9ebb6p-1, 0x1.0855c884b450ep-1, 0x1.705826e49f318p-55},
    {0x1.301c82ac40260p-1, 0x1.0ab76bece14d2p-1, -0x1.fd6c935453f66p-56},
    {0x1.2eb4ea1fed14bp-1, 0x1.0d163ccb9d6b8p-1, -0x1.f7b9a9a8bc30fp-57},
    {0x1.2d50a012d50a0p-1, 0x1.0f7241c9b497dp-1, 0x1.3a8443b9db19dp-55},
    {0x1.2bef98e5a3711p-1, 0x1.11cb81787ccf8p-1, 0x1.02387ab1fcc90p-55},
    {0x1.2a91c92f3c105p-1, 0x1.1422025243d45p-1, -0x1.ad0e24adb489ep-58},
    {0x1.293725bb804a5p-1, 0x1.1675cababa60ep-1, 0x1.ce63eab883717p-60},
    {0x1.27dfa38a1ce4dp-1, 0x1.18c6e0ff5cf06p-1, 0x1.765142c2c671fp-58},
    {0x1.268b37cd60127p-1, 0x1.1b154b57da29fp-1, -0x1.011eb47db6a99p-57},
    {0x1.2539d7e9177b2p-1, 0x1.1d610fe677003p-1, 0x1.09d58d91e58f2p-58},
    {0x1.23eb79717605bp-1, 0x1.1faa34b87094cp-1, 0x1.817b8f7a193b0p-58},
    {0x1.22a0122a0122ap-1, 0x1.21f0bfc65beecp-1, -0x1.e24f0c9187c92p-57},
    {0x1.21579804855e6p-1, 0x1.2434b6f483934p-1, -0x1.debb8cf0f6d11p-57},
    {0x1.2012012012012p-1, 0x1.26762013430e0p-1, -0x1.96a95781c6727p-56},
    {0x1.1ecf43c7fb84cp-1, 0x1.28b500df60783p-1, -0x1.43f60605aaab3p-55},
    {0x1.1d8f5672e4abdp-1, 0x1.2af15f02640adp-1, 0x1.cb064524aceb0p-57},
    {0x1.1c522fc1ce059p-1, 0x1.2d2b4012edc9ep-1, -0x1.51162c99b1cabp-55},
    {0x1.1b17c67f2bae3p-1, 0x1.2f62a99509546p-1, 0x1.6c686739ffd99p-56},
    {0x1.19e0119e0119ep-1, 0x1.3197a0fa7fe6ap-1, 0x1.d6348fb97128fp-57},
    {0x1.18ab083902bdbp-1, 0x1.33ca2ba328995p-1, -0x1.bf28b3205ede1p-56},
    {0x1.1778a191bd684p-1, 0x1.35fa4edd36ea0p-1, 0x1.27d4680964362p-60},
    {0x1.1648d50fc3201p-1, 0x1.38280fe58797fp-1, -0x1.015bd362a6e5dp-55},
    {0x1.151b9a3fdd5c9p-1, 0x1.3a5373e7ebdfap-1, -0x1.cd8f775b8f76ep-55},
    {0x1.13f0e8d344724p-1, 0x1.3c7c7fff73206p-1, -0x1.be80db7025bedp-56},
    {0x1.12c8b89edc0acp-1, 0x1.3ea33936b2f5cp-1, -0x1.f099168a1360bp-55},
    {0x1.11a3019a74826p-1, 0x1.40c7a4880dce9p-1, 0x1.14f22de7fc9e1p-56},
    {0x1.107fbbe011080p-1, 0x1.42e9c6ddf80bfp-1, 0x1.657dc7a65061dp-56},
    {0x1.0f5edfab325a2p-1, 0x1.4509a5133bb0ap-1, 0x1.40fe2852d7b5ap-55},
    {0x1.0e40655826011p-1, 0x1.472743f33aaadp-1, 0x1.8d6cf012a2948p-56},
    {0x1.0d24456359e3ap-1, 0x1.4942a83a2fc07p-1, 0x1.ed0c544652b5ap-55},
    {0x1.0c0a7868b4171p-1, 0x1.4b5bd6956e274p-1, -0x1.c87a06beea773p-55},
    {0x1.0af2f722eecb5p-1, 0x1.4d72d3a39fd00p-1, 0x1.1cd4d414e008dp-55},
    {0x1.09ddba6af8360p-1, 0x1.4f87a3f5026e9p-1, -0x1.e8ca8b1bcea9dp-55},
    {0x1.08cabb37565e2p-1, 0x1.519a4c0ba3446p-1, 0x1.9b32128e4a77fp-55},
    {0x1.07b9f29b8eae2p-1, 0x1.53aad05b99b7dp-1, -0x1.55c8b052e2539p-55},
    {0x1.06ab59c7912fbp-1, 0x1.55b9354b40bcdp-1, 0x1.e4197a357cb37p-56},
    {0x1.059eea0727586p-1, 0x1.57c57f336f191p-1, -0x1.e953a3bc88192p-55},
    {0x1.04949cc1664c5p-1, 0x1.59cfb25fae87ep-1, -0x1.172904559c6b6p-58},
    {0x1.038c6b78247fcp-1, 0x1.5bd7d30e71c73p-1, 0x1.bf8da6db2b45cp-57},
    {0x1.02864fc7729e9p-1, 0x1.5ddde57149923p-1, 0x1.dcfa37d75ef28p-55},
    {0x1.0182436517a37p-1, 0x1.5fe1edad18919p-1, -0x1.ca8b610e18dbfp-55},
    {0x1.0080402010080p-1, 0x1.61e3efda46467p-1, -0x1.a1b727edefae3p-55},
};

// exp_normal constants (|x| <= 700, degree-13 Estrin Taylor polynomial).
inline constexpr double kExpNormalMaxAbs = 700.0;
inline constexpr double kExpNormalInvLn2 = 1.44269504088896338700e+00;
inline constexpr double kExpNormalLn2Hi = 6.93147180369123816490e-01;
inline constexpr double kExpNormalLn2Lo = 1.90821492927058770002e-10;
inline constexpr double kExpNormalP2 = 0.5;
inline constexpr double kExpNormalP3 = 1.0 / 6.0;
inline constexpr double kExpNormalP4 = 1.0 / 24.0;
inline constexpr double kExpNormalP5 = 1.0 / 120.0;
inline constexpr double kExpNormalP6 = 1.0 / 720.0;
inline constexpr double kExpNormalP7 = 1.0 / 5040.0;
inline constexpr double kExpNormalP8 = 1.0 / 40320.0;
inline constexpr double kExpNormalP9 = 1.0 / 362880.0;
inline constexpr double kExpNormalP10 = 1.0 / 3628800.0;
inline constexpr double kExpNormalP11 = 1.0 / 39916800.0;
inline constexpr double kExpNormalP12 = 1.0 / 479001600.0;
inline constexpr double kExpNormalP13 = 1.0 / 6227020800.0;

// exp_tab / exp_scalar constants (|x| <= 700, <= 1 ULP).
inline constexpr double kExpTabMaxAbs = 700.0;
inline constexpr double kExpInvLn2N = 0x1.71547652b82fep+7;  // 128 / ln 2
inline constexpr double kExpTabHi = 0x1.62e42fee00000p-8;
inline constexpr double kExpTabLo = 0x1.a39ef35793c76p-40;
inline constexpr double kExpC2 = 0.5;
inline constexpr double kExpC3 = 1.0 / 6.0;
inline constexpr double kExpC4 = 1.0 / 24.0;
inline constexpr double kExpC5 = 1.0 / 120.0;

// log1p_scalar / log_scalar constants.
inline constexpr double kLog1pTinyMax = 0.0625;
inline constexpr double kLog1pT2 = -0.5;
inline constexpr double kLog1pT3 = 1.0 / 3.0;
inline constexpr double kLog1pT4 = -0.25;
inline constexpr double kLog1pT5 = 1.0 / 5.0;
inline constexpr double kLog1pT6 = -1.0 / 6.0;
inline constexpr double kLog1pT7 = 1.0 / 7.0;
inline constexpr double kLog1pT8 = -1.0 / 8.0;
inline constexpr double kLog1pT9 = 1.0 / 9.0;
inline constexpr double kLog1pT10 = -1.0 / 10.0;
inline constexpr double kLog1pT11 = 1.0 / 11.0;
inline constexpr double kLog1pT12 = -1.0 / 12.0;
inline constexpr double kLog1pT13 = 1.0 / 13.0;

// fdlibm split of ln 2 (kLn2Hi has 32 trailing zero bits) and minimax
// coefficients for e_log.c / s_log1p.c.
inline constexpr double kLn2Hi = 6.93147180369123816490e-01;
inline constexpr double kLn2Lo = 1.90821492927058770002e-10;
inline constexpr uint64_t kLogMagic = 0x00095f619980c433ULL;
inline constexpr double kLog1pLp1 = 6.666666666666735130e-01;
inline constexpr double kLog1pLp2 = 3.999999999940941908e-01;
inline constexpr double kLog1pLp3 = 2.857142874366239149e-01;
inline constexpr double kLog1pLp4 = 2.222219843214978396e-01;
inline constexpr double kLog1pLp5 = 1.818357216161805012e-01;
inline constexpr double kLog1pLp6 = 1.531383769920937332e-01;
inline constexpr double kLog1pLp7 = 1.479819860511658591e-01;
inline constexpr double kLog1pUnitSqrt2 = 1.41421356237309514547e+00;
inline constexpr double kLog1pUnitCorrScale = 0.6;

// expm1_scalar constants.
inline constexpr double kExpm1TinyMax = 0.0625;
inline constexpr double kExpm1ZeroMax = 0x1.0p-54;
inline constexpr double kExpm1E6 = 1.0 / 720.0;
inline constexpr double kExpm1E7 = 1.0 / 5040.0;
inline constexpr double kExpm1E8 = 1.0 / 40320.0;
inline constexpr double kExpm1E9 = 1.0 / 362880.0;
inline constexpr double kExpm1E10 = 1.0 / 3628800.0;
inline constexpr double kExpm1E11 = 1.0 / 39916800.0;

// erfc rational approximation constants (fdlibm s_erf.c).
inline constexpr double kErfcNearMax = 1.25;
inline constexpr double kErfcR0Thresh = 0.84375;
inline constexpr double kErfcR2Thresh = 2.857142857142857;
inline constexpr double kErfcClamp = 27.5;
inline constexpr double kErfcErx = 8.45062911510467529297e-01;
inline constexpr double kErfcHiOff = 0.5625;
inline constexpr int kErfcExpBias = 600;
inline constexpr double kErfcExpUnscale = 0x1p-600;

inline constexpr double kErfcNearN0[7] = {1.28379167095512558561e-01,
                                          -3.25042107247001499370e-01,
                                          -2.84817495755985104766e-02,
                                          -5.77027029648944159157e-03,
                                          -2.37630166566501626084e-05,
                                          0.0,
                                          0.0};
inline constexpr double kErfcNearN1[7] = {
    -2.36211856075265944077e-03, 4.14856118683748331666e-01,
    -3.72207876035701323847e-01, 3.18346619901161753674e-01,
    -1.10894694282396677476e-01, 3.54783043256182359371e-02,
    -2.16637559486879084300e-03};
inline constexpr double kErfcNearD0[6] = {
    3.97917223959155352819e-01,  6.50222499887672944485e-02,
    5.08130628187576562776e-03,  1.32494738004321644526e-04,
    -3.96022827877536812320e-06, 0.0};
inline constexpr double kErfcNearD1[6] = {
    1.06420880400844228286e-01, 5.40397917702171048937e-01,
    7.18286544141962662868e-02, 1.26171219808761642112e-01,
    1.36370839120290507362e-02, 1.19844998467991074170e-02};

inline constexpr double kErfcFarN2[8] = {
    -9.86494403484714822705e-03, -6.93858572707181764372e-01,
    -1.05586262253232909814e+01, -6.23753324503260060396e+01,
    -1.62396669462573470355e+02, -1.84605092906711035994e+02,
    -8.12874355063065934246e+01, -9.81432934416914548592e+00};
inline constexpr double kErfcFarN3[8] = {
    -9.86494292470009928597e-03, -7.99283237680523006574e-01,
    -1.77579549177547519889e+01, -1.60636384855821916062e+02,
    -6.37566443368389627722e+02, -1.02509513161107724954e+03,
    -4.83519191608651397019e+02, 0.0};
inline constexpr double kErfcFarD2[8] = {
    1.96512716674392571292e+01, 1.37657754143519042600e+02,
    4.34565877475229228821e+02, 6.45387271733267880336e+02,
    4.29008140027567833386e+02, 1.08635005541779435134e+02,
    6.57024977031928170135e+00, -6.04244152148580987438e-02};
inline constexpr double kErfcFarD3[8] = {
    3.03380607434824582924e+01,  3.25792512996573918826e+02,
    1.53672958608443695994e+03,  3.19985821950859553908e+03,
    2.55305040643316442583e+03,  4.74528541206955367215e+02,
    -2.24409524465858183362e+01, 0.0};

// lgamma rational/Stirling approximation constants (fdlibm e_lgamma_r.c).
inline constexpr double kLgammaLaneMin = 0x1p-1022;
inline constexpr double kLgammaLaneMax = 0x1p58;
inline constexpr uint32_t kLgammaLoMaxHi = 0x3fecccccU;
inline constexpr uint32_t kLgammaLoI0Hi = 0x3FE76944U;
inline constexpr uint32_t kLgammaLoI1Hi = 0x3FCDA661U;
inline constexpr uint32_t kLgammaHiI0Hi = 0x3FFBB4C3U;
inline constexpr uint32_t kLgammaHiI1Hi = 0x3FF3B4C4U;

inline constexpr double kLgammaA[12] = {
    7.72156649015328655494e-02, 3.22467033424113591611e-01,
    6.73523010531292681824e-02, 2.05808084325167332806e-02,
    7.38555086081402883957e-03, 2.89051383673415629091e-03,
    1.19270763183362067845e-03, 5.10069792153511336608e-04,
    2.20862790713908385557e-04, 1.08011567247583939954e-04,
    2.52144565451257326939e-05, 4.48640949618915160150e-05};
inline constexpr double kLgammaTC = 1.46163214496836224576e+00;
inline constexpr double kLgammaTF = -1.21486290535849611461e-01;
inline constexpr double kLgammaTT = -3.63867699703950536541e-18;
inline constexpr double kLgammaT[15] = {
    4.83836122723810047042e-01, -1.47587722994593911752e-01,
    6.46249402391333854778e-02, -3.27885410759859649565e-02,
    1.79706750811820387126e-02, -1.03142241298341437450e-02,
    6.10053870246291332635e-03, -3.68452016781138256760e-03,
    2.25964780900612472250e-03, -1.40346469989232843813e-03,
    8.81081882437654011382e-04, -5.38595305356740546715e-04,
    3.15632070903625950361e-04, -3.12754168375120860518e-04,
    3.35529192635519073543e-04};
inline constexpr double kLgammaU[6] = {
    -7.72156649015328655494e-02, 6.32827064025093366517e-01,
    1.45492250137234768737e+00,  9.77717527963372745603e-01,
    2.28963728064692451092e-01,  1.33810918536787660377e-02};
inline constexpr double kLgammaV[5] = {
    2.45597793713041134822e+00, 2.12848976379893395361e+00,
    7.69285150456672783825e-01, 1.04222645593369134254e-01,
    3.21709242282423911810e-03};
inline constexpr double kLgammaS[7] = {
    -7.72156649015328655494e-02, 2.14982415960608852501e-01,
    3.25778796408930981787e-01,  1.46350472652464452805e-01,
    2.66422703033638609560e-02,  1.84028451407337715652e-03,
    3.19475326584100867617e-05};
inline constexpr double kLgammaR[6] = {
    1.39200533467621045958e+00, 7.21935547567138069525e-01,
    1.71933865632803078993e-01, 1.86459191715652901344e-02,
    7.77942496381893596434e-04, 7.32668430744625636189e-06};
inline constexpr double kLgammaW[7] = {
    4.18938533204672725052e-01,  8.33333333333329678849e-02,
    -2.77777777728775536470e-03, 7.93650558643019558500e-04,
    -5.95187557450339963135e-04, 8.36339918996282139126e-04,
    -1.63092934096575273989e-03};

// digamma minimax rational approximation constants.
// Small region [1, 2]: digamma(x) = t * (c0_hi + (c0_lo + t * P(t)/Q(t)))
// where t = (x - root_hi) - root_lo, degree (5, 5) (<= 1.8 ULP on [1, 2],
// 0.5 ULP near the root 1.4616321449683623, fewer ops than uncentered).
// Big region [2, +inf): digamma(x) = log_dd(x) - 0.5/x - z * P(z)/Q(z)
// with z = 1/x^2 in [0, 0.25], degree (6, 6) (<= 0.89 ULP across [2, +inf)).
inline constexpr double kDigammaPi = 3.1415926535897932384626433832795;
inline constexpr double kDigammaRootHi = 0x1.762d86356be3fp+0;
inline constexpr double kDigammaRootLo = 0x1.b86a722197829p-54;
inline constexpr double kDigammaSmallC0Hi = 0x1.ef72bc8ee38acp-1;
inline constexpr double kDigammaSmallC0Lo = -0x1.3879eb97bf58dp-55;
inline constexpr double kDigammaSmallN[6] = {
    -0x1.c563b54aa1a35p-2, -0x1.d0eb8aa2829bfp-2,  -0x1.40664d4f9cf48p-3,
    -0x1.56d72d91a8516p-6, -0x1.ca1a182330137p-11, -0x1.f8fc6b23a1fb2p-23};
inline constexpr double kDigammaSmallD[5] = {
    0x1.9bf8caddbbf75p+0, 0x1.d86022aecc276p-1, 0x1.de59eec9704d4p-3,
    0x1.a2aebc3a46dddp-6, 0x1.e4c15516af2f9p-11};
inline constexpr double kDigammaBigN[7] = {
    0x1.5555555555555p-4, 0x1.a5f30a5e162fcp+0, 0x1.4e5b279711ee1p+3,
    0x1.9ea933536435bp+4, 0x1.8822007acf3a3p+4, 0x1.c7d5159cfd883p+2,
    0x1.27b16d53117fap-2};
inline constexpr double kDigammaBigD[6] = {
    0x1.3e0fe1602a3b7p+4, 0x1.fd4b912c058bfp+6, 0x1.42d4db47ed9b8p+8,
    0x1.413906c26ae8ep+8, 0x1.ac1ebd618fa9ep+6, 0x1.de288aee4a22bp+2};

// lbeta Stirling difference constants (DLMF 5.11.1, matches Stan Math).
inline constexpr double kLbetaStirlingUseful = 10.0;
inline constexpr double kLbetaHalfLogTwoPi = 0.9189385332046727417803297364056;
inline constexpr double kLbetaStirling[6] = {
    0.0833333333333333333333333,   -0.00277777777777777777777778,
    0.000793650793650793650793651, -0.000595238095238095238095238,
    0.000841750841750841750841751, -0.00191752691752691752691753};

// Standard normal CDF (Phi) and inverse CDF (inv_Phi, Wichura AS241).
inline constexpr double kPhiInvSqrtTwo = 0.70710678118654752440084436210485;
inline constexpr double kPhiInvSqrtTwoPi = 0.39894228040143267793994605993438;
inline constexpr double kSqrtTwoPi = 2.5066282746310005024157652848110;
inline constexpr double kPhiUnderflowX = -37.5;
inline constexpr double kPhiOverflowX = 8.25;

inline constexpr double kInvPhiBigInt = 2000000000.0;
inline constexpr double kInvPhiMirrorMin = 0.9999;
inline constexpr double kInvPhiTinyMin = 8e-311;
inline constexpr double kInvPhiA[8] = {
    3.3871328727963666080e+00, 1.3314166789178437745e+02,
    1.9715909503065514427e+03, 1.3731693765509461125e+04,
    4.5921953931549871457e+04, 6.7265770927008700853e+04,
    3.3430575583588128105e+04, 2.5090809287301226727e+03};
inline constexpr double kInvPhiB[7] = {
    4.2313330701600911252e+01, 6.8718700749205790830e+02,
    5.3941960214247511077e+03, 2.1213794301586595867e+04,
    3.9307895800092710610e+04, 2.8729085735721942674e+04,
    5.2264952788528545610e+03};
inline constexpr double kInvPhiC[8] = {
    1.42343711074968357734e+00, 4.63033784615654529590e+00,
    5.76949722146069140550e+00, 3.64784832476320460504e+00,
    1.27045825245236838258e+00, 2.41780725177450611770e-01,
    2.27238449892691845833e-02, 7.74545014278341407640e-04};
inline constexpr double kInvPhiD[7] = {
    2.05319162663775882187e+00, 1.67638483018380384940e+00,
    6.89767334985100004550e-01, 1.48103976427480074590e-01,
    1.51986665636164571966e-02, 5.47593808499534494600e-04,
    1.05075007164441684324e-09};
inline constexpr double kInvPhiE[8] = {
    6.65790464350110377720e+00, 5.46378491116411436990e+00,
    1.78482653991729133580e+00, 2.96560571828504891230e-01,
    2.65321895265761230930e-02, 1.24266094738807843860e-03,
    2.71155556874348757815e-05, 2.01033439929228813265e-07};
inline constexpr double kInvPhiF[7] = {
    5.99832206555887937690e-01, 1.36929880922735805310e-01,
    1.48753612908506148525e-02, 7.86869131145613259100e-04,
    1.84631831751005468180e-05, 1.42151175831644588870e-07,
    2.04426310338993978564e-15};

}  // namespace math_tables
}  // namespace veclift

#endif

"""
The fast walk of the DEM sampler, which `DetectorErrorModel.compile_sampler(..., fast=True)`,
`DetectorErrorModel.sample(..., fast=True)` and `Program.sample_detectors(method="dem")` use.

It draws from the same law as the default walk of `sdim.dem` (every mechanism fires
independently with its probability and, when it fires, adds a uniform element of the subgroup its
generators span, or a row of its table), from another random stream, so its rows differ from the
default walk's under the same seed.  It is opt-in for that reason: the default walk keeps its rows.

The walk.  Shots come in blocks of 256, block c drawn from the xoshiro256** state of block c of
the seed's stream (`sdim.dem._BlockStream`, the states the default walk starts its blocks from).
Within a block the mechanisms are visited in bins, and within a bin mechanism by mechanism: the
positions of a bin of n mechanisms are j * 256 + s for its j-th mechanism and shot s, and a
geometric skip goes from one candidate position to the next, so a block reads each mechanism's
entries in order and writes into one block of rows that stays in cache.  The default walk visits
the shots in order instead, which reads the entries of the mechanisms that fire in a shot from
all over the model.  At q = 2 the block's rows are bits in one flat buffer, which is copied to the
output rows or spread into one value per entry when the block is done.

The law.  A subgroup mechanism of probability p and r generators fires with probability
p' = min(p, 1) * (1 - q**-r) and then adds sum_g a_g * generator_g for a coefficient vector
(a_g) drawn uniformly among the q**r - 1 that are not all 0.  That is the law of the default walk,
which fires with min(p, 1) and draws (a_g) among all q**r vectors: the zero vector adds nothing,
and every other vector has probability min(p, 1) / q**r either way.  A table mechanism fires with
min(p, 1) and draws a row of its table from the table's alias table, as the default walk does.
Bins hold the mechanisms of one kind, one number of generators and one class of p' (the binary
exponent and the top 3 bits of the mantissa, as in the default walk), so the p' of a bin are
within a factor 9/8 of its largest, pmax.  A candidate of a mechanism with p' < pmax is kept with
probability p' / pmax (a 63-bit threshold), so it fires with probability p' to within 2**-63.

The skip after a candidate is floor(ln(u) / ln(1 - pmax)) for u uniform on (0, 1), the number of
failures before the next success of coins of probability pmax.  u is (2 m + 1) * 2**-54 for the
top 53 bits m of a generator output, and ln(u) is computed with integer steps, a table of 256
logarithms and a polynomial of degree 5 (`_log_unit`), using only additions, multiplications and
conversions in a fixed order.  Its error is below 4e-16 * max(1, |ln(u)|) (2.8e-16 measured), about
what a correctly rounded logarithm of a float u gives, since u itself is a float.  ln(1 - pmax) is
rounded correctly once per bin, with Python's `decimal`.  So the results do not depend on the platform's math
library, and every number the walk computes is the same on every platform, with or without the
JIT.

Coefficients.  At q = 2 a mechanism of r <= 64 generators draws one 64-bit output and uses its top
r bits, bit 63 - g for generator g, drawing again while they are all 0 (a mechanism of one
generator draws nothing).  With more than 64 generators, generator g uses bit 63 - g % 64 of the
(g // 64)-th of ceil(r / 64) outputs.  At odd or composite q > 2 a mechanism of one generator draws
a in [1, q) by Lemire's method on the top 32 bits of an output (q - 1 for the bound), and one of r
>= 2 generators draws each a_g in [0, q) the same way, drawing all of them again while they are all
0.  A table mechanism draws its row as the default walk does.

Cost.  A block costs one skip per bin, plus the work of its candidates: a skip and its entries,
plus a draw for thinning or coefficients where needed, and the rows of the block once, to clear
and copy them.  So a shot costs about its fired mechanisms' entries plus its output, at any q:
nothing is indexed by a residue, and residue products use Montgomery multiplication below 2**64.
Compiling costs a few vector passes over the model's entries plus one correctly rounded logarithm
per bin.
"""

from __future__ import annotations

import functools
import sys

import numpy as np

from ._lazy_jit import _kernel

# The shots of a block, as in sdim.dem (_SAMPLE_CHUNK), so the blocks have the same states.
_BLOCK = 256
_BLOCK_SHIFT = 8

# ln(1 + (2 i + 1) / 512) for i = 0 .. 255, the logarithms of the centres of the 256 intervals of
# [1, 2) that _log_unit uses, each correctly rounded (computed with `decimal` at 40 digits).
_LN_C = np.array([float.fromhex(h) for h in (
    "0x1.ff802a9ab10e6p-10", "0x1.7ee11ebd82e94p-8", "0x1.3e7295d25a7d9p-7", "0x1.bcf712c74384cp-7",
    "0x1.1d7f7eb9eebe7p-6", "0x1.5c45a51b8d389p-6", "0x1.9ace7551cc514p-6", "0x1.d91a66c543cc4p-6",
    "0x1.0b94f7c196176p-5", "0x1.2a7ec2214e873p-5", "0x1.494acc34d911cp-5", "0x1.67f94f094bd98p-5",
    "0x1.868a83083f6cfp-5", "0x1.a4fe9ffa3d235p-5", "0x1.c355dd0921f2dp-5", "0x1.e19070c276016p-5",
    "0x1.ffae9119b9303p-5", "0x1.0ed839b5526fep-4", "0x1.1dcb263db1944p-4", "0x1.2cb0283f5de1fp-4",
    "0x1.3b87598b1b6eep-4", "0x1.4a50d3aa1b040p-4", "0x1.590cafdf01c28p-4", "0x1.67bb0726ec0fcp-4",
    "0x1.765bf23a6be13p-4", "0x1.84ef898e8282ap-4", "0x1.9375e55595edep-4", "0x1.a1ef1d8061cd4p-4",
    "0x1.b05b49bee43fep-4", "0x1.beba818146765p-4", "0x1.cd0cdbf8c13e1p-4", "0x1.db5270187d927p-4",
    "0x1.e98b549671467p-4", "0x1.f7b79fec37ddfp-4", "0x1.02ebb42bf3d4bp-3", "0x1.09f561ee719c3p-3",
    "0x1.10f8e422539b1p-3", "0x1.17f6458fca611p-3", "0x1.1eed90e2dc2c3p-3", "0x1.25ded0abc6ad2p-3",
    "0x1.2cca0f5f5f251p-3", "0x1.33af575770e4fp-3", "0x1.3a8eb2d31a376p-3", "0x1.41682bf727bc0p-3",
    "0x1.483bccce6e3ddp-3", "0x1.4f099f4a230b2p-3", "0x1.55d1ad4232d6fp-3", "0x1.5c940075972b9p-3",
    "0x1.6350a28aaa758p-3", "0x1.6a079d0f7aad2p-3", "0x1.70b8f97a1aa75p-3", "0x1.7764c128f2127p-3",
    "0x1.7e0afd630c274p-3", "0x1.84abb75865139p-3", "0x1.8b46f8223625bp-3", "0x1.91dcc8c340bdep-3",
    "0x1.986d3228180cap-3", "0x1.9ef83d2769a34p-3", "0x1.a57df28244dcdp-3", "0x1.abfe5ae46124cp-3",
    "0x1.b2797ee46320cp-3", "0x1.b8ef670420c3bp-3", "0x1.bf601bb0e44e2p-3", "0x1.c5cba543ae425p-3",
    "0x1.cc320c0176502p-3", "0x1.d293581b6b3e7p-3", "0x1.d8ef91af31d5ep-3", "0x1.df46c0c722d2fp-3",
    "0x1.e598ed5a87e2fp-3", "0x1.ebe61f4dd7b0bp-3", "0x1.f22e5e72f105dp-3", "0x1.f871b28955045p-3",
    "0x1.feb0233e607ccp-3", "0x1.0274dc16c232fp-2", "0x1.058f3c703ebc6p-2", "0x1.08a73667c57afp-2",
    "0x1.0bbccdb0d24bdp-2", "0x1.0ed005f657da4p-2", "0x1.11e0e2dad9cb7p-2", "0x1.14ef67f88685ap-2",
    "0x1.17fb98e15095dp-2", "0x1.1b05791f07b49p-2", "0x1.1e0d0c33716bep-2", "0x1.211255986160cp-2",
    "0x1.241558bfd1404p-2", "0x1.27161913f853dp-2", "0x1.2a1499f762bc9p-2", "0x1.2d10dec508583p-2",
    "0x1.300aead06350cp-2", "0x1.3302c16586588p-2", "0x1.35f865c93293ep-2", "0x1.38ebdb38ed321p-2",
    "0x1.3bdd24eb14b6ap-2", "0x1.3ecc460ef5f50p-2", "0x1.41b941cce0beep-2", "0x1.44a41b463c47cp-2",
    "0x1.478cd5959b3d9p-2", "0x1.4a7373cecf997p-2", "0x1.4d57f8fefe27fp-2", "0x1.503a682cb1cb3p-2",
    "0x1.531ac457ee77ep-2", "0x1.55f9107a43ee2p-2", "0x1.58d54f86e02f2p-2", "0x1.5baf846aa1b19p-2",
    "0x1.5e87b20c2954ap-2", "0x1.615ddb4bec13cp-2", "0x1.64320304447c0p-2", "0x1.67042c0983e31p-2",
    "0x1.69d4592a0362cp-2", "0x1.6ca28d2e34985p-2", "0x1.6f6ecad8b2292p-2", "0x1.723914e6500e1p-2",
    "0x1.75016e0e2ba62p-2", "0x1.77c7d901bb914p-2", "0x1.7a8c586cdf544p-2", "0x1.7d4eeef5eec6ep-2",
    "0x1.800f9f3dc94cbp-2", "0x1.82ce6bdfe4d9dp-2", "0x1.858b57725cc43p-2", "0x1.8846648600624p-2",
    "0x1.8aff95a661780p-2", "0x1.8db6ed59e272dp-2", "0x1.906c6e21c4754p-2", "0x1.93201a7a35337p-2",
    "0x1.95d1f4da5ca0ap-2", "0x1.9881ffb46a6f0p-2", "0x1.9b303d75a361fp-2", "0x1.9ddcb0866e742p-2",
    "0x1.a0875b4a61d17p-2", "0x1.a33040204fa63p-2", "0x1.a5d7616252c37p-2", "0x1.a87cc165db199p-2",
    "0x1.ab20627bba0a0p-2", "0x1.adc246f02e8ffp-2", "0x1.b062710af141bp-2", "0x1.b300e30f402a3p-2",
    "0x1.b59d9f3bea7c2p-2", "0x1.b838a7cb5c1f0p-2", "0x1.bad1fef3a9165p-2", "0x1.bd69a6e698c47p-2",
    "0x1.bfffa1d1b1084p-2", "0x1.c293f1de4137cp-2", "0x1.c52699316cf6bp-2", "0x1.c7b799ec36eb0p-2",
    "0x1.ca46f62b8b4e7p-2", "0x1.ccd4b0084a5efp-2", "0x1.cf60c99752adap-2", "0x1.d1eb44e98b4c9p-2",
    "0x1.d474240beddd6p-2", "0x1.d6fb6907907eap-2", "0x1.d98115e1af9b6p-2", "0x1.dc052c9bb79acp-2",
    "0x1.de87af334e71bp-2", "0x1.e1089fa25d168p-2", "0x1.e387ffdf18d76p-2", "0x1.e605d1dc0c92fp-2",
    "0x1.e882178821d52p-2", "0x1.eafcd2cea9d71p-2", "0x1.ed7605976663bp-2", "0x1.efedb1c692a08p-2",
    "0x1.f263d93cebbb7p-2", "0x1.f4d87dd7b97e6p-2", "0x1.f74ba170d6c7dp-2", "0x1.f9bd45deb9ea4p-2",
    "0x1.fc2d6cf47cf1ap-2", "0x1.fe9c1881e5cffp-2", "0x1.0084a529b7386p-1", "0x1.01ba8219265a4p-1",
    "0x1.02efa3f23d29cp-1", "0x1.04240b965e54cp-1", "0x1.0557b9e55634ep-1", "0x1.068aafbd5e9dap-1",
    "0x1.07bcedfb229fdp-1", "0x1.08ee7579c2413p-1", "0x1.0a1f4712d6292p-1", "0x1.0b4f639e73429p-1",
    "0x1.0c7ecbf32e533p-1", "0x1.0dad80e61f87bp-1", "0x1.0edb834ae5f5ep-1", "0x1.1008d3f3ab146p-1",
    "0x1.113573b126282p-1", "0x1.126163529fa7ap-1", "0x1.138ca3a5f494fp-1", "0x1.14b7357799cd1p-1",
    "0x1.15e119929f4e4p-1", "0x1.170a50c0b374ap-1", "0x1.1832dbca262d9p-1", "0x1.195abb75ec21ap-1",
    "0x1.1a81f089a1d56p-1", "0x1.1ba87bc98ec1bp-1", "0x1.1cce5df8a8622p-1", "0x1.1df397d8953bfp-1",
    "0x1.1f182a29afdb0p-1", "0x1.203c15ab09c7ap-1", "0x1.215f5b1a6e729p-1", "0x1.2281fb346619fp-1",
    "0x1.23a3f6b438a53p-1", "0x1.24c54e53f0793p-1", "0x1.25e602cc5d447p-1", "0x1.270614d516c38p-1",
    "0x1.282585247f7d3p-1", "0x1.2944546fc777ap-1", "0x1.2a62836aeee59p-1", "0x1.2b8012c8c8cc1p-1",
    "0x1.2c9d033afda0fp-1", "0x1.2db955720de23p-1", "0x1.2ed50a1d54a5ap-1", "0x1.2ff021eb0a221p-1",
    "0x1.310a9d8846312p-1", "0x1.32247da102ca6p-1", "0x1.333dc2e01e776p-1", "0x1.34566def5ec14p-1",
    "0x1.356e7f7772978p-1", "0x1.3685f81ff4b07p-1", "0x1.379cd88f6de2bp-1", "0x1.38b3216b5778ep-1",
    "0x1.39c8d3581d7ecp-1", "0x1.3addeef92107fp-1", "0x1.3bf274f0ba70dp-1", "0x1.3d0665e03b98fp-1",
    "0x1.3e19c267f2182p-1", "0x1.3f2c8b27296cep-1", "0x1.403ec0bc2d256p-1", "0x1.415063c44b02cp-1",
    "0x1.426174dbd5167p-1", "0x1.4371f49e23d9dp-1", "0x1.4481e3a59840ep-1", "0x1.4591428b9dc68p-1",
    "0x1.46a011e8ac745p-1", "0x1.47ae52544ae44p-1", "0x1.48bc0465103d8p-1", "0x1.49c928b0a62bep-1",
    "0x1.4ad5bfcbcad23p-1", "0x1.4be1ca4a52b78p-1", "0x1.4ced48bf2aaf4p-1", "0x1.4df83bbc59bc8p-1",
    "0x1.4f02a3d302f06p-1", "0x1.500c819367434p-1", "0x1.5115d58ce769cp-1", "0x1.521ea04e05a45p-1",
    "0x1.5326e264678adp-1", "0x1.542e9c5cd7d2fp-1", "0x1.5535cec348128p-1", "0x1.563c7a22d27ccp-1",
    "0x1.57429f05bb9b9p-1", "0x1.58483df574044p-1", "0x1.594d577a9a07ep-1", "0x1.5a51ec1cfb5f4p-1",
    "0x1.5b55fc6396d2bp-1", "0x1.5c5988d49dddep-1", "0x1.5d5c91f5764f0p-1", "0x1.5e5f184abbe28p-1",
    "0x1.5f611c5841d9fp-1", "0x1.60629ea1148fdp-1", "0x1.61639fa77b069p-1", "0x1.62641fecf8743p-1",
)])
# 2**-63 / (1 + (2 i + 1) / 512) = 2**-54 / (513 + 2 i), with one rounding.
_INV_C = np.array([float.fromhex(h) for h in (
    "0x1.ff007fc01ff00p-64", "0x1.fd04794a10e6ap-64", "0x1.fb0c610d5e939p-64", "0x1.f9182b6813bafp-64",
    "0x1.f727cce5f530ap-64", "0x1.f53b3a3fa204ep-64", "0x1.f3526859b8cecp-64", "0x1.f16d4c4401f17p-64",
    "0x1.ef8bdb389ebadp-64", "0x1.edae0a9b3d3a5p-64", "0x1.ebd3cff850b0cp-64", "0x1.e9fd21044e799p-64",
    "0x1.e829f39aef509p-64", "0x1.e65a3dbe74d6bp-64", "0x1.e48df596f3394p-64", "0x1.e2c511719ee16p-64",
    "0x1.e0ff87c01e100p-64", "0x1.df3d4f17de4dbp-64", "0x1.dd7e5e316d94cp-64", "0x1.dbc2abe7d71d4p-64",
    "0x1.da0a2f3803b41p-64", "0x1.d854df401d855p-64", "0x1.d6a2b33ef7448p-64", "0x1.d4f3a293769cap-64",
    "0x1.d347a4bc01d34p-64", "0x1.d19eb155f08a4p-64", "0x1.cff8c01cff8c0p-64", "0x1.ce55c8eac7900p-64",
    "0x1.ccb5c3b636e3ap-64", "0x1.cb18a8930de60p-64", "0x1.c97e6fb15e44dp-64", "0x1.c7e7115d0ce95p-64",
    "0x1.c65285fd56843p-64", "0x1.c4c0c61456a8ep-64", "0x1.c331ca3e91679p-64", "0x1.c1a58b327f576p-64",
    "0x1.c01c01c01c01cp-64", "0x1.be9526d0769fap-64", "0x1.bd10f365451b6p-64", "0x1.bb8f609879493p-64",
    "0x1.ba10679bd8488p-64", "0x1.b89401b89401cp-64", "0x1.b71a284ee6b34p-64", "0x1.b5a2d4d5b081fp-64",
    "0x1.b42e00da17007p-64", "0x1.b2bba5ff26a23p-64", "0x1.b14bbdfd760e6p-64", "0x1.afde42a2cb482p-64",
    "0x1.ae732dd1c2a09p-64", "0x1.ad0a798177693p-64", "0x1.aba41fbd2e5b1p-64", "0x1.aa401aa401aa4p-64",
    "0x1.a8de64688ebabp-64", "0x1.a77ef750a56dap-64", "0x1.a621cdb4f8fdfp-64", "0x1.a4c6e200d2637p-64",
    "0x1.a36e2eb1c432dp-64", "0x1.a217ae575ff2fp-64", "0x1.a0c35b92ecdf1p-64", "0x1.9f713117200d0p-64",
    "0x1.9e2129a7d5f0ap-64", "0x1.9cd34019cd340p-64", "0x1.9b876f5262dd1p-64", "0x1.9a3db2474fb98p-64",
    "0x1.98f603fe670a0p-64", "0x1.97b05f8d56652p-64", "0x1.966cc01966cc0p-64", "0x1.952b20d73ee97p-64",
    "0x1.93eb7d0aa6759p-64", "0x1.92add0064ab74p-64", "0x1.9172152b841ddp-64", "0x1.903847ea1cec1p-64",
    "0x1.8f0063c018f00p-64", "0x1.8dca64397e408p-64", "0x1.8c9644f01efbcp-64", "0x1.8b64018b64019p-64",
    "0x1.8a3395c018a34p-64", "0x1.8904fd503744bp-64", "0x1.87d8340ab6e97p-64", "0x1.86ad35cb59a84p-64",
    "0x1.8583fe7a7c018p-64", "0x1.845c8a0ce5129p-64", "0x1.8336d48397a24p-64", "0x1.8212d9eba4018p-64",
    "0x1.80f0965dfabcbp-64", "0x1.7fd005ff40180p-64", "0x1.7eb124ffa053bp-64", "0x1.7d93ef9aa4b46p-64",
    "0x1.7c7862170949fp-64", "0x1.7b5e78c693733p-64", "0x1.7a463005e918cp-64", "0x1.792f843c689c3p-64",
    "0x1.781a71dc01782p-64", "0x1.7706f5610d8d0p-64", "0x1.75f50b522b17cp-64", "0x1.74e4b040174e5p-64",
    "0x1.73d5e0c5899f7p-64", "0x1.72c899870f91fp-64", "0x1.71bcd732e940ap-64", "0x1.70b29680e66fap-64",
    "0x1.6fa9d43244380p-64", "0x1.6ea28d118b474p-64", "0x1.6d9cbdf26eaefp-64", "0x1.6c9863b1ab429p-64",
    "0x1.6b957b34e7803p-64", "0x1.6a94016a94017p-64", "0x1.6993f349cc726p-64", "0x1.68954dd2390bap-64",
    "0x1.67980e0bf08c7p-64", "0x1.669c31075ab40p-64", "0x1.65a1b3dd13357p-64", "0x1.64a893adcd25fp-64",
    "0x1.63b0cda236e1cp-64", "0x1.62ba5eeade65ep-64", "0x1.61c544c0161c5p-64", "0x1.60d17c61da198p-64",
    "0x1.5fdf0317b5c6fp-64", "0x1.5eedd630a9fb3p-64", "0x1.5dfdf303137b6p-64", "0x1.5d0f56ec91e57p-64",
    "0x1.5c21ff51ef005p-64", "0x1.5b35e99f06714p-64", "0x1.5a4b1346add2bp-64", "0x1.596179c29d2cep-64",
    "0x1.58791a9357ccep-64", "0x1.5791f34015792p-64", "0x1.56ac0156ac015p-64", "0x1.55c7426b79286p-64",
    "0x1.54e3b4194ce66p-64", "0x1.5401540154015p-64", "0x1.53201fcb02fb1p-64", "0x1.5240152401524p-64",
    "0x1.516131c015161p-64", "0x1.508373590ec9cp-64", "0x1.4fa6d7aeb597cp-64", "0x1.4ecb5c86b3d24p-64",
    "0x1.4df0ffac83c01p-64", "0x1.4d17bef15cb4ep-64", "0x1.4c3f982c20723p-64", "0x1.4b68893948d1cp-64",
    "0x1.4a928ffad5b5cp-64", "0x1.49bdaa583b401p-64", "0x1.48e9d63e504d1p-64", "0x1.4817119f3d325p-64",
    "0x1.47455a726abf2p-64", "0x1.4674aeb4717e9p-64", "0x1.45a50c670938fp-64", "0x1.44d67190f8b43p-64",
    "0x1.4408dc3e05b22p-64", "0x1.433c4a7ee52b4p-64", "0x1.4270ba692bc4dp-64", "0x1.41a62a173e821p-64",
    "0x1.40dc97a843ae8p-64", "0x1.4014014014014p-64", "0x1.3f4c65072bf74p-64", "0x1.3e85c12a9d651p-64",
    "0x1.3dc013dc013dcp-64", "0x1.3cfb5b51698ebp-64", "0x1.3c3795c553afbp-64", "0x1.3b74c1769aa5cp-64",
    "0x1.3ab2dca869b81p-64", "0x1.39f1e5a22f36ep-64", "0x1.3931daaf8f721p-64", "0x1.3872ba2057e04p-64",
    "0x1.37b4824872744p-64", "0x1.36f7317fd9212p-64", "0x1.363ac622898b1p-64", "0x1.357f3e9078e5bp-64",
    "0x1.34c4992d87fd9p-64", "0x1.340ad461776d3p-64", "0x1.3351ee97dbfc6p-64", "0x1.3299e6401329ap-64",
    "0x1.31e2b9cd37dc2p-64", "0x1.312c67b6173eep-64", "0x1.3076ee7525c2cp-64", "0x1.2fc24c8874486p-64",
    "0x1.2f0e8071a5703p-64", "0x1.2e5b88b5e3104p-64", "0x1.2da963ddd3cfbp-64", "0x1.2cf8107590e67p-64",
    "0x1.2c478d0c9c013p-64", "0x1.2b97d835d548ep-64", "0x1.2ae8f087718d0p-64", "0x1.2a3ad49af0907p-64",
    "0x1.298d830d13780p-64", "0x1.28e0fa7dd35a3p-64", "0x1.2835399057efdp-64", "0x1.278a3eeaee650p-64",
    "0x1.26e009370049cp-64", "0x1.263697210aa18p-64", "0x1.258de75895121p-64", "0x1.24e5f89029305p-64",
    "0x1.243ec97d49eaep-64", "0x1.239858d86b11fp-64", "0x1.22f2a55ce8fc5p-64", "0x1.224dadc900489p-64",
    "0x1.21a970ddc5ba7p-64", "0x1.2105ed5f1e336p-64", "0x1.20632213b6c6dp-64", "0x1.1fc10dc4fce8bp-64",
    "0x1.1f1faf3f16b64p-64", "0x1.1e7f0550db594p-64", "0x1.1ddf0ecbcb841p-64", "0x1.1d3fca840a074p-64",
    "0x1.1ca13750547fep-64", "0x1.1c035409fc1dfp-64", "0x1.1b661f8cde833p-64", "0x1.1ac998b75eb90p-64",
    "0x1.1a2dbe6a5e3e4p-64", "0x1.19928f89362b7p-64", "0x1.18f80af9b06dcp-64", "0x1.185e2fa401186p-64",
    "0x1.17c4fc72bfcb9p-64", "0x1.172c7052e1316p-64", "0x1.16948a33b08fap-64", "0x1.15fd4906c96f1p-64",
    "0x1.1566abc011567p-64", "0x1.14d0b155b19aep-64", "0x1.143b58c01143bp-64", "0x1.13a6a0f9cf01ep-64",
    "0x1.131288ffbb3b6p-64", "0x1.127f0fd0d2295p-64", "0x1.11ec346e36092p-64", "0x1.1159f5db29606p-64",
    "0x1.10c8531d0952ep-64", "0x1.10374b3b480aap-64", "0x1.0fa6dd3f67322p-64", "0x1.0f170834f27fap-64",
    "0x1.0e87cb297a51ep-64", "0x1.0df9252c8e5e6p-64", "0x1.0d6b154fb86f9p-64", "0x1.0cdd9aa677344p-64",
    "0x1.0c50b446391f3p-64", "0x1.0bc4614657569p-64", "0x1.0b38a0c010b39p-64", "0x1.0aad71ce84d16p-64",
    "0x1.0a22d38eaf2bfp-64", "0x1.0998c51f624d5p-64", "0x1.090f45a1430aap-64", "0x1.08865436c3cf7p-64",
    "0x1.07fdf0041ff7cp-64", "0x1.0776182f57386p-64", "0x1.06eecbe029155p-64", "0x1.06680a4010668p-64",
    "0x1.05e1d27a3ee9cp-64", "0x1.055c23bb98e2ap-64", "0x1.04d6fd32b0c7bp-64", "0x1.04525e0fc2fcbp-64",
    "0x1.03ce4584b19a0p-64", "0x1.034ab2c50040dp-64", "0x1.02c7a505cffbfp-64", "0x1.02451b7ddb2d2p-64",
    "0x1.01c315657186bp-64", "0x1.014191f674111p-64", "0x1.00c0906c513cfp-64", "0x1.0040100401004p-64",
)])
# ln 2, correctly rounded.
_LN2 = float.fromhex("0x1.62e42fefa39efp-1")
# Below this probability ln(1 - p) comes from its series, above it directly (see _log_keep).
_SERIES_BELOW = 1e-25

# The kinds of a bin.
_LINE = 0        # q = 2, one generator: no coefficient draw
_SUB_WORD = 1    # q = 2, 2 to 64 generators: one 64-bit draw of coefficient bits
_SUB_WORDS = 2   # q = 2, more than 64 generators: several 64-bit draws
_TABLE = 3       # a table mechanism (any q)
_SUB_ONE = 4     # q > 2, one generator: a in [1, q)
_SUB_MANY = 5    # q > 2, two generators or more: each a_g in [0, q), not all 0

# A thinning threshold that means "keep every candidate" (p' equals the bin's largest).
_KEEP_ALL = np.uint64(1 << 63)


def _clz64(x):
    """The number of leading zero bits of the uint64 x (64 for 0)."""
    return np.uint64(64 - int(x).bit_length())


def _load8(a, i):
    """The 8 bytes a[i:i + 8] of a uint8 array as one uint64, in the machine's byte order."""
    return np.frombuffer(a[i:i + 8].tobytes(), dtype=np.uint64)[0]


def _store8(a, i, v):
    """Writes the uint64 v into the 8 bytes a[i:i + 8] of a uint8 array, in the machine's byte order."""
    a[i:i + 8] = np.array([v], dtype=np.uint64).view(np.uint8)


@_kernel(inline="always")
def _log_unit(r):
    """
    ln(u) for u = (2 m + 1) * 2**-54, m the top 53 bits of the uint64 r, so u is in (0, 1) and
    uniform when r is.

    With n = 2 m + 1 = 2**e * x / 2**63 (x the top-aligned n), ln(u) = (e - 54) ln 2 + ln(x / 2**63).
    The top 8 bits of x below its leading one pick the interval [1 + i / 256, 1 + (i + 1) / 256) of
    x / 2**63, whose centre c_i has a tabled logarithm, and ln(x / 2**63) = ln(c_i) + ln(1 + t) with
    t = (x / 2**63 - c_i) / c_i, |t| < 1 / 513, from the series of ln(1 + t) up to t**5, evaluated
    in Estrin's form so that its steps do not wait on each other.  Only integer operations,
    conversions, additions and multiplications run, each rounded once, in a fixed order, so the
    result is the same on every platform.
    """
    n = (r >> np.uint64(10)) | np.uint64(1)
    lz = _clz64(n)
    x = n << lz
    i = np.int64((x >> np.uint64(55)) & np.uint64(255))
    centre = np.uint64(0x8000000000000000) + (np.uint64(i) << np.uint64(55)) + np.uint64(0x40000000000000)
    t = np.float64(np.int64(x - centre)) * _INV_C[i]
    t2 = t * t
    lo = t + t2 * -0.5
    hi = 0.3333333333333333 + t * -0.25 + t2 * 0.2
    p = lo + (t2 * t) * hi
    return np.float64(np.int64(9) - np.int64(lz)) * _LN2 + (_LN_C[i] + p)


@_kernel(inline="always")
def _next(s0, s1, s2, s3):
    """One step of xoshiro256** (as sdim.dem._next_u64): the output and the new state."""
    m = s1 * np.uint64(5)
    result = ((m << np.uint64(7)) | (m >> np.uint64(57))) * np.uint64(9)
    t = s1 << np.uint64(17)
    s2 ^= s0
    s3 ^= s1
    s1 ^= s2
    s0 ^= s3
    s2 ^= t
    s3 = (s3 << np.uint64(45)) | (s3 >> np.uint64(19))
    return result, s0, s1, s2, s3


@_kernel(inline="always")
def _table_row(tab_info, tab_keep, tab_alias, tb, s0, s1, s2, s3):
    """
    The row of table tb that a firing draws, as the default walk draws it: a slot uniform among
    the rows by Lemire's method on the top 32 bits of an output, then the slot's row or its
    alias by the next output.  Returns (row, state).
    """
    low32 = np.uint64(0xFFFFFFFF)
    n_alt = tab_info[tb, 1]
    alt = np.int64(0)
    if n_alt > 1:
        while True:
            r, s0, s1, s2, s3 = _next(s0, s1, s2, s3)
            prod = (r >> np.uint64(32)) * np.uint64(n_alt)
            if (prod & low32) >= np.uint64(tab_info[tb, 4]):
                break
        alt = np.int64(prod >> np.uint64(32))
        r, s0, s1, s2, s3 = _next(s0, s1, s2, s3)
        if r >= tab_keep[tab_info[tb, 0] + alt]:
            alt = tab_alias[tab_info[tb, 0] + alt]
    return alt, s0, s1, s2, s3


@_kernel(inline="always")
def _bin_lines(first, total, inv, thr, ent_ptr, ent, gshift, row_bits, buf, s0, s1, s2, s3):
    """
    The candidates of one bin of lines (q = 2, one generator) in a block of `_walk_bits`: their
    skips, thinning and entries.  Returns the generator's state.
    """
    one = np.uint64(1)
    m63 = np.uint64(63)
    six = np.uint64(6)
    gsh = np.uint64(gshift)
    posf = -1.0
    while True:
        r, s0, s1, s2, s3 = _next(s0, s1, s2, s3)
        posf += 1.0 + np.floor(_log_unit(r) * inv)
        if posf >= total:
            break
        pos = np.uint64(np.int64(posf))
        j = first + (pos >> np.uint64(8))
        s = pos & np.uint64(255)
        th = thr[j]
        if th != _KEEP_ALL:
            r, s0, s1, s2, s3 = _next(s0, s1, s2, s3)
            if (r >> one) >= th:
                continue
        e = np.uint64(ent_ptr[j])
        e1 = np.uint64(ent_ptr[j + one])
        xr = s * row_bits
        while e < e1:
            x = xr + (np.uint64(ent[e]) >> gsh)
            buf[x >> six] ^= one << (x & m63)
            e += one
    return s0, s1, s2, s3


@_kernel(inline="always")
def _bin_words(first, total, inv, rank, thr, ent_ptr, ent, gshift, row_bits, buf, s0, s1, s2, s3):
    """
    The candidates of one bin of subgroup mechanisms with 2 to 64 generators at q = 2 in a block
    of `_walk_bits`: each firing draws its coefficient bits from one output (see the module
    docstring).  Returns the generator's state.
    """
    one = np.uint64(1)
    zero = np.uint64(0)
    m63 = np.uint64(63)
    six = np.uint64(6)
    gsh = np.uint64(gshift)
    gmask = (one << gsh) - one
    top = np.uint64(64 - rank)
    posf = -1.0
    while True:
        r, s0, s1, s2, s3 = _next(s0, s1, s2, s3)
        posf += 1.0 + np.floor(_log_unit(r) * inv)
        if posf >= total:
            break
        pos = np.uint64(np.int64(posf))
        j = first + (pos >> np.uint64(8))
        s = pos & np.uint64(255)
        th = thr[j]
        if th != _KEEP_ALL:
            r, s0, s1, s2, s3 = _next(s0, s1, s2, s3)
            if (r >> one) >= th:
                continue
        while True:
            r, s0, s1, s2, s3 = _next(s0, s1, s2, s3)
            if (r >> top) != zero:
                break
        e = np.uint64(ent_ptr[j])
        e1 = np.uint64(ent_ptr[j + one])
        xr = s * row_bits
        while e < e1:
            code = np.uint64(ent[e])
            x = xr + (code >> gsh)
            buf[x >> six] ^= ((r >> (m63 - (code & gmask))) & one) << (x & m63)
            e += one
    return s0, s1, s2, s3


@_kernel(inline="always")
def _bin_general(first, total, inv, kind, rank, thr, ent_ptr, ent, gshift, tab_of, tab_info, tab_keep, tab_alias,
                 tab_coef, row_bits, buf, sw, s0, s1, s2, s3):
    """
    The candidates of one bin of table mechanisms, or of subgroup mechanisms with more than 64
    generators, at q = 2 in a block of `_walk_bits`.  sw is scratch space for the coefficient
    bits, one word per 64 generators.  Returns the generator's state.
    """
    one = np.uint64(1)
    zero = np.uint64(0)
    m63 = np.uint64(63)
    six = np.uint64(6)
    gsh = np.uint64(gshift)
    gmask = (one << gsh) - one
    nw = (rank + 63) >> 6
    posf = -1.0
    while True:
        r, s0, s1, s2, s3 = _next(s0, s1, s2, s3)
        posf += 1.0 + np.floor(_log_unit(r) * inv)
        if posf >= total:
            break
        pos = np.uint64(np.int64(posf))
        j = first + (pos >> np.uint64(8))
        s = pos & np.uint64(255)
        th = thr[j]
        if th != _KEEP_ALL:
            r, s0, s1, s2, s3 = _next(s0, s1, s2, s3)
            if (r >> one) >= th:
                continue
        if kind == _TABLE:
            tb = tab_of[j]
            alt, s0, s1, s2, s3 = _table_row(tab_info, tab_keep, tab_alias, tb, s0, s1, s2, s3)
            base = tab_info[tb, 2] + alt * tab_info[tb, 3]
            for i in range(nw):
                sw[i] = zero
            for g in range(tab_info[tb, 3]):
                if tab_coef[base + g] & one:
                    sw[g >> 6] |= one << np.uint64(63 - (g & 63))
        else:
            last = np.uint64(64 * nw - rank)
            while True:
                nonzero = False
                for i in range(nw):
                    r, s0, s1, s2, s3 = _next(s0, s1, s2, s3)
                    if i == nw - 1:
                        r = (r >> last) << last
                    sw[i] = r
                    if r != zero:
                        nonzero = True
                if nonzero:
                    break
        e = np.uint64(ent_ptr[j])
        e1 = np.uint64(ent_ptr[j + one])
        xr = s * row_bits
        while e < e1:
            code = np.uint64(ent[e])
            g = code & gmask
            x = xr + (code >> gsh)
            buf[x >> six] ^= ((sw[g >> six] >> (m63 - (g & m63))) & one) << (x & m63)
            e += one
    return s0, s1, s2, s3


@_kernel(nogil=True)
def _walk_bits(c_lo, c_hi, states, bin_ptr, bin_inv, bin_kind, bin_rank, thr, ent_ptr, ent, gshift, tab_of,
               tab_info, tab_keep, tab_alias, tab_coef, nd, no, out_det, out_obs, packed, little, byte_rows):
    """
    Draws blocks c_lo .. c_hi - 1 of a model at q = 2 into rows c * 256 onwards of out_det and
    out_obs (those that exist), from the states states[c].

    The mechanisms are in bin order: bin b holds mechanisms bin_ptr[b] .. bin_ptr[b + 1] - 1, all
    of kind bin_kind[b] with bin_rank[b] generators, and 1 / ln(1 - pmax) of the bin is bin_inv[b].
    Mechanism j keeps a candidate when the top 63 bits of an output are below thr[j], or always
    when thr[j] is _KEEP_ALL.  Its entries are ent[ent_ptr[j]:ent_ptr[j + 1]], each the target
    times 2**gshift plus the generator's index g in the mechanism.  The target is a detector below
    nd, and an observable nd + k otherwise.  tab_of[j] is the table of a table mechanism.  Each bin
    runs in its own function (`_bin_lines`, `_bin_words`, `_bin_general`), which keeps the few
    values of its loop in registers.

    Each block's rows are bits in a flat buffer, row s at bit s * 8 * ceil(n / 8) for n detectors
    (observables apart): the layout of stim's bit_packed=True rows, one after the other.  With
    `packed`, the buffer's bytes are copied to the rows of out_det and out_obs (uint8, ceil(n / 8)
    columns).  Otherwise each bit becomes one entry of out_det and out_obs (any integer dtype, n
    columns).  `little` says that a uint64 word's byte k holds its bits 8 k .. 8 k + 7, so the
    bytes are copied as they are.  Otherwise they are taken out of the words by shifts.  With
    `byte_rows` (little-endian, and out_det and out_obs C-contiguous uint8), one value per entry is
    written 8 entries at a time.
    """
    rows = out_obs.shape[0]
    nbd = (nd + 7) >> 3
    nbo = (no + 7) >> 3
    row_bytes = nbd + nbo
    row_bits = np.uint64(8 * row_bytes)
    buf = np.zeros(32 * row_bytes + 1, dtype=np.uint64)
    n_bins = bin_ptr.shape[0] - 1
    most = 1
    for b in range(n_bins):
        most = max(most, (bin_rank[b] + 63) >> 6)
    sw = np.zeros(most, dtype=np.uint64)
    for c in range(c_lo, c_hi):
        s0 = states[c, 0]
        s1 = states[c, 1]
        s2 = states[c, 2]
        s3 = states[c, 3]
        buf[:] = 0
        for b in range(n_bins):
            first = np.uint64(bin_ptr[b])
            total = np.float64((bin_ptr[b + 1] - bin_ptr[b]) * 256)
            kind = bin_kind[b]
            if kind == _LINE:
                s0, s1, s2, s3 = _bin_lines(first, total, bin_inv[b], thr, ent_ptr, ent, gshift, row_bits, buf,
                                            s0, s1, s2, s3)
            elif kind == _SUB_WORD:
                s0, s1, s2, s3 = _bin_words(first, total, bin_inv[b], bin_rank[b], thr, ent_ptr, ent, gshift,
                                            row_bits, buf, s0, s1, s2, s3)
            else:
                s0, s1, s2, s3 = _bin_general(first, total, bin_inv[b], kind, bin_rank[b], thr, ent_ptr, ent,
                                              gshift, tab_of, tab_info, tab_keep, tab_alias, tab_coef, row_bits,
                                              buf, sw, s0, s1, s2, s3)
        # The block's rows that the output holds.
        row0 = c * 256
        n_rows = min(256, rows - row0)
        if n_rows <= 0:
            continue
        if packed:
            _copy_rows(buf, row_bytes, 0, out_det, row0, n_rows, nbd, little)
            _copy_rows(buf, row_bytes, nbd, out_obs, row0, n_rows, nbo, little)
        else:
            _spread_bits(buf, row_bytes, 0, out_det, row0, n_rows, nd, byte_rows)
            _spread_bits(buf, row_bytes, nbd, out_obs, row0, n_rows, no, byte_rows)


@_kernel(inline="always")
def _copy_rows(words, row_bytes, offset, out, row0, n_rows, width, little):
    """
    Copies bytes offset .. offset + width - 1 of rows 0 .. n_rows - 1 of the buffer `words` (rows
    of row_bytes bytes, byte k of word w being bits 8 k .. 8 k + 7 of it) to rows row0 onwards of out,
    a C-contiguous uint8 array of width columns.  `little` says that a word's bytes are stored in
    that order, so they are copied as they are, 8 at a time (a last group of 8 may overlap the one
    before it, and every write stays inside the row).
    """
    one = np.uint64(1)
    eight = np.uint64(8)
    wu = np.uint64(width)
    if wu == np.uint64(0) or n_rows <= 0:
        return
    flat = out.reshape(-1)
    if little:
        src = words.view(np.uint8)
        for s in range(n_rows):
            i0 = np.uint64(s * row_bytes + offset)
            o0 = np.uint64((row0 + s) * width)
            if wu >= eight:
                i = np.uint64(0)
                while i + eight < wu:
                    _store8(flat, o0 + i, _load8(src, i0 + i))
                    i += eight
                _store8(flat, o0 + wu - eight, _load8(src, i0 + wu - eight))
            else:
                i = np.uint64(0)
                while i < wu:
                    flat[o0 + i] = src[i0 + i]
                    i += one
    else:
        for s in range(n_rows):
            i0 = np.uint64(s * row_bytes + offset)
            o0 = np.uint64((row0 + s) * width)
            i = np.uint64(0)
            while i < wu:
                k = i0 + i
                flat[o0 + i] = np.uint8((words[k >> np.uint64(3)] >> ((k & np.uint64(7)) << np.uint64(3)))
                                        & np.uint64(255))
                i += one


@_kernel(inline="always")
def _spread_byte(b):
    """A uint64 whose byte k is bit k of the byte b (0 or 1), for k = 0 .. 7."""
    x = (np.uint64(b) * np.uint64(0x0101010101010101)) & np.uint64(0x8040201008040201)
    return ((x + np.uint64(0x7F7F7F7F7F7F7F7F)) >> np.uint64(7)) & np.uint64(0x0101010101010101)


@_kernel(inline="always")
def _spread_bits(words, row_bytes, offset, out, row0, n_rows, width, fast):
    """
    Writes bit t of byte offset onwards of row s of the buffer (rows of row_bytes bytes) into
    out[row0 + s, t], for t < width.  With `fast`, which says that out is a C-contiguous uint8
    array and the machine little-endian, out takes 8 values per store: each byte of bits spreads into the 8 bytes of a word (`_spread_byte`), and a
    last group of 8 overlaps the one before it.  Any other out takes one value at a time.
    """
    one = np.uint64(1)
    eight = np.uint64(8)
    wu = np.uint64(width)
    if wu == np.uint64(0) or n_rows <= 0:
        return
    if fast and wu >= eight:
        src = words.view(np.uint8)
        flat = out.reshape(-1)
        full = wu >> np.uint64(3)
        tail = wu - eight
        for s in range(n_rows):
            i0 = np.uint64(s * row_bytes + offset)
            o0 = np.uint64((row0 + s) * width)
            j = np.uint64(0)
            while j < full:
                _store8(flat, o0 + (j << np.uint64(3)), _spread_byte(src[i0 + j]))
                j += one
            if wu & np.uint64(7):
                k = i0 + (tail >> np.uint64(3))
                b = ((np.uint64(src[k]) | (np.uint64(src[k + one]) << eight)) >> (tail & np.uint64(7))) & np.uint64(255)
                _store8(flat, o0 + tail, _spread_byte(b))
        return
    for s in range(n_rows):
        base = np.uint64(8 * (s * row_bytes + offset))
        row = out[row0 + s]
        t = np.uint64(0)
        while t < wu:
            x = base + t
            row[t] = (words[x >> np.uint64(6)] >> (x & np.uint64(63))) & one
            t += one


@_kernel(nogil=True)
def _walk_residues(c_lo, c_hi, states, bin_ptr, bin_inv, bin_kind, bin_rank, thr, gen_ptr, ent_ptr, ent_tgt,
                   ent_val, tab_of, tab_info, tab_keep, tab_alias, tab_coef, q, nprime, nd, buf, out_det, out_obs):
    """
    Draws blocks c_lo .. c_hi - 1 of a model at q > 2 (or any q) into rows c * 256 onwards of
    out_det and out_obs (those that exist), from the states states[c].

    The bins and thresholds are those of `_walk_bits`.  Mechanism j has the generators
    gen_ptr[j] .. gen_ptr[j + 1] - 1, and generator g the entries ent_ptr[g] .. ent_ptr[g + 1] - 1
    of ent_tgt (a column: detectors, then observables) and ent_val (the coefficient, times 2**32
    mod q for odd q, for Montgomery products with nprime = -q**-1 mod 2**32, and plain for even q
    with nprime 0).  buf is a (256, columns) scratch array of a dtype that holds q - 1, where a block's
    residues add up before they are copied to the output rows, whose dtype holds q - 1 too.
    """
    low32 = np.uint64(0xFFFFFFFF)
    qu = np.uint64(q)
    one_less = np.uint64(q - 1)
    thresh = np.uint64((1 << 32) % q)
    thresh1 = np.uint64((1 << 32) % (q - 1)) if q > 2 else np.uint64(0)
    rows = out_obs.shape[0]
    n_bins = bin_ptr.shape[0] - 1
    most = 1
    for b in range(n_bins):
        most = max(most, bin_rank[b])
    coef = np.zeros(most, dtype=np.uint64)
    for c in range(c_lo, c_hi):
        s0 = states[c, 0]
        s1 = states[c, 1]
        s2 = states[c, 2]
        s3 = states[c, 3]
        buf[:] = 0
        for b in range(n_bins):
            first = np.uint64(bin_ptr[b])
            total = np.float64((bin_ptr[b + 1] - bin_ptr[b]) * 256)
            inv = bin_inv[b]
            kind = bin_kind[b]
            rank = bin_rank[b]
            posf = -1.0
            while True:
                r, s0, s1, s2, s3 = _next(s0, s1, s2, s3)
                posf += 1.0 + np.floor(_log_unit(r) * inv)
                if posf >= total:
                    break
                pos = np.uint64(np.int64(posf))
                j = first + (pos >> np.uint64(8))
                s = np.int64(pos & np.uint64(255))
                th = thr[j]
                if th != _KEEP_ALL:
                    r, s0, s1, s2, s3 = _next(s0, s1, s2, s3)
                    if (r >> np.uint64(1)) >= th:
                        continue
                n_gen = np.int64(gen_ptr[j + np.uint64(1)] - gen_ptr[j])
                if kind == _SUB_ONE:
                    while True:
                        r, s0, s1, s2, s3 = _next(s0, s1, s2, s3)
                        prod = (r >> np.uint64(32)) * one_less
                        if (prod & low32) >= thresh1:
                            break
                    coef[0] = (prod >> np.uint64(32)) + np.uint64(1)
                elif kind == _SUB_MANY:
                    while True:
                        nonzero = False
                        for g in range(n_gen):
                            while True:
                                r, s0, s1, s2, s3 = _next(s0, s1, s2, s3)
                                prod = (r >> np.uint64(32)) * qu
                                if (prod & low32) >= thresh:
                                    break
                            a = prod >> np.uint64(32)
                            coef[g] = a
                            if a != np.uint64(0):
                                nonzero = True
                        if nonzero:
                            break
                else:
                    tb = tab_of[j]
                    alt, s0, s1, s2, s3 = _table_row(tab_info, tab_keep, tab_alias, tb, s0, s1, s2, s3)
                    base = tab_info[tb, 2] + alt * n_gen
                    for g in range(n_gen):
                        coef[g] = tab_coef[base + g]
                g0 = gen_ptr[j]
                for g in range(n_gen):
                    a = coef[g]
                    if a == np.uint64(0):
                        continue
                    for e in range(ent_ptr[g0 + g], ent_ptr[g0 + g + 1]):
                        if nprime != np.uint64(0):
                            prod = a * np.uint64(ent_val[e])
                            m = ((prod & low32) * nprime) & low32
                            x = (prod + m * qu) >> np.uint64(32)
                            inc = np.int64(x - qu if x >= qu else x)
                        else:
                            inc = np.int64((a * np.uint64(ent_val[e])) % qu)
                        t = ent_tgt[e]
                        y = np.int64(buf[s, t]) + inc
                        buf[s, t] = y - q if y >= q else y
        row0 = c * 256
        n_rows = min(256, rows - row0)
        if n_rows > 0:
            _copy_residues(buf, out_det, out_obs, row0, n_rows, nd)


@_kernel(inline="always")
def _copy_residues(buf, out_det, out_obs, row0, n_rows, nd):
    """Copies rows 0 .. n_rows - 1 of buf (detectors, then observables) to rows row0 onwards of out_det and out_obs."""
    one = np.uint64(1)
    width = np.uint64(buf.shape[1])
    ndu = np.uint64(nd)
    no = width - ndu
    src = buf.reshape(-1)
    det = out_det.reshape(-1)
    obs = out_obs.reshape(-1)
    for s in range(n_rows):
        i0 = np.uint64(s) * width
        o0 = np.uint64(row0 + s) * ndu
        t = np.uint64(0)
        while t < ndu:
            det[o0 + t] = src[i0 + t]
            t += one
        o1 = np.uint64(row0 + s) * no
        i1 = i0 + ndu
        t = np.uint64(0)
        while t < no:
            obs[o1 + t] = src[i1 + t]
            t += one


@functools.lru_cache(maxsize=4096)
def _log_keep(p: float) -> float:
    """
    ln(1 - p) for p in [0, 1), correctly rounded to a float (computed with `decimal`).  A model has
    few distinct bin probabilities, so the last 4096 are kept.
    """
    from decimal import Decimal, localcontext
    with localcontext() as ctx:
        ctx.prec = 50
        x = Decimal(p)
        if p < _SERIES_BELOW:
            # -p - p**2 / 2 is ln(1 - p) to within p**3, far below the rounding of a float.
            return float(-x - x * x / 2)
        return float((1 - x).ln())


@functools.lru_cache(maxsize=4096)
def _keep_factor(q: int, r: int) -> float:
    """1 - q**-r, correctly rounded to a float."""
    if r * (q.bit_length() - 1) > 1100:
        return 1.0
    from fractions import Fraction
    return float(1 - Fraction(1, q ** r))


class FastWalk:
    """
    A model packed for the fast walk (see the module docstring).  `draw` fills rows from blocks of
    a `sdim.dem._BlockStream`.

    Memory: per kept mechanism, an offset and a threshold (16 bytes).  Per entry, 4 bytes at q = 2
    (8 when a target is 2**26 or more, or a mechanism has more than 64 generators), and 16 bytes at
    q > 2 plus 8 per generator.  And the tables of the model.

    Raises:
        ValueError: If a mechanism probability is NaN, the dimension is not between 1 and
            2**31 - 1, or a mechanism at q = 2 has 65536 generators or more.
    """

    def __init__(self, dem):
        from .dem import _MAX_SAMPLE_DIMENSION
        q = int(dem.dimension)
        if not 1 <= q <= _MAX_SAMPLE_DIMENSION:
            raise ValueError(f"sample() needs a dimension between 1 and 2**31 - 1, not {q}")
        self.dimension = q
        self.num_detectors = nd = int(dem.num_detectors)
        self.num_observables = no = int(dem.num_observables)
        self.empty = True
        if not dem.mechanisms:
            return
        mech_prob, n_gens, sizes, ent_tgt, ent_val = dem._flatten()
        if np.isnan(mech_prob).any():
            raise ValueError("a mechanism probability is NaN")
        tables = dem._table_arrays()
        n_mech = len(n_gens)
        mech_table = tables[0] if tables is not None else np.full(n_mech, -1, dtype=np.int64)
        gen_ptr = np.zeros(n_mech + 1, dtype=np.int64)
        np.cumsum(n_gens, out=gen_ptr[1:])
        ent_ptr = np.zeros(len(sizes) + 1, dtype=np.int64)
        np.cumsum(sizes, out=ent_ptr[1:])
        # The entries that change a shot, and the mechanism and generator of each.
        live = ent_val != 0
        gen_of = np.repeat(np.arange(len(sizes), dtype=np.int64), sizes)
        mech_of_gen = np.repeat(np.arange(n_mech, dtype=np.int64), n_gens)
        live_count = np.bincount(mech_of_gen[gen_of[live]], minlength=n_mech)
        # p' (see the module docstring), by the number of generators.
        prob = np.minimum(mech_prob, 1.0)
        is_table = mech_table >= 0
        factor = np.ones(n_mech)
        for r in np.unique(n_gens[~is_table]).tolist():
            if r > 0:
                factor[(n_gens == r) & ~is_table] = _keep_factor(q, r)
        prob = np.where(is_table, prob, prob * factor)
        kept = np.flatnonzero((prob > 0) & (live_count > 0) & ((n_gens > 0) | is_table))
        if not len(kept):
            return
        self.empty = False
        ranks = n_gens[kept]
        if q == 2:
            kinds = np.where(is_table[kept], _TABLE,
                             np.where(ranks == 1, _LINE, np.where(ranks <= 64, _SUB_WORD, _SUB_WORDS)))
            if int(ranks.max()) >= 1 << 16:
                raise ValueError("the fast walk takes mechanisms of at most 65535 generators at q = 2. Use the "
                                 "default walk (fast=False) for this model")
        else:
            kinds = np.where(is_table[kept], _TABLE, np.where(ranks == 1, _SUB_ONE, _SUB_MANY))
        mant, expo = np.frexp(prob[kept])
        pclass = expo.astype(np.int64) * 8 + np.floor((2.0 * mant - 1.0) * 8.0).astype(np.int64)
        # Bins by class, then kind, then number of generators, and mechanisms by index within a bin.
        order = np.lexsort((kept, ranks, kinds, pclass))
        mechs = kept[order]
        key_class, key_kind, key_rank = pclass[order], kinds[order], ranks[order]
        new_bin = np.ones(len(mechs), dtype=bool)
        new_bin[1:] = (np.diff(key_class) != 0) | (np.diff(key_kind) != 0) | (np.diff(key_rank) != 0)
        starts = np.flatnonzero(new_bin)
        self.bin_ptr = np.append(starts, len(mechs)).astype(np.int64)
        p_sorted = prob[mechs]
        pmax = np.maximum.reduceat(p_sorted, starts)
        self.bin_inv = np.array([1.0 / _log_keep(p) if p < 1.0 else -0.0 for p in pmax.tolist()], dtype=np.float64)
        self.bin_kind = key_kind[starts].astype(np.int64)
        self.bin_rank = key_rank[starts].astype(np.int64)
        ratio = p_sorted / np.repeat(pmax, np.diff(self.bin_ptr))
        scaled = ratio * 2.0 ** 63
        thr = np.floor(np.minimum(scaled, 2.0 ** 63 - 1024)).astype(np.int64).astype(np.uint64)
        thr[scaled >= 2.0 ** 63] = _KEEP_ALL
        self.thr = thr
        self.tab_of = mech_table[mechs].astype(np.int64)
        if tables is not None:
            self.tables = tables[1:]
        else:
            from .dem import _NO_TABLES
            self.tables = _NO_TABLES
        # Entries in the new order of the mechanisms, generator by generator.
        position = np.full(n_mech, -1, dtype=np.int64)
        position[mechs] = np.arange(len(mechs), dtype=np.int64)
        entry_mech = mech_of_gen[gen_of]
        take = live & (position[entry_mech] >= 0)
        take_idx = np.flatnonzero(take)
        new_pos = position[entry_mech[take_idx]]
        perm = np.argsort(new_pos, kind="stable")
        take_idx = take_idx[perm]
        tgt = ent_tgt[take_idx]
        if q == 2:
            g_in_mech = gen_of[take_idx] - gen_ptr[entry_mech[take_idx]]
            # A row of the block's buffer holds the detector bytes, then the observable bytes.
            tgt = np.where(tgt < nd, tgt, tgt - nd + 8 * ((nd + 7) // 8))
            n_targets = 8 * ((nd + 7) // 8 + (no + 7) // 8)
            if n_targets <= 1 << 26 and int(ranks.max()) <= 64:
                self.gshift = 6
                self.ent = ((tgt << 6) | g_in_mech).astype(np.uint32)
            else:
                self.gshift = 16
                self.ent = ((tgt << 16) | g_in_mech).astype(np.int64)
            counts = np.bincount(new_pos, minlength=len(mechs))
            self.ent_ptr = np.zeros(len(mechs) + 1, dtype=np.int64)
            np.cumsum(counts, out=self.ent_ptr[1:])
            self.cost = float(np.dot(p_sorted, counts + 2) + len(starts) / _BLOCK)
        else:
            # Every generator of a kept mechanism, in order, and the live entries of each.
            gens = _generators_of(mechs, gen_ptr)
            gen_counts = np.bincount(gen_of[take_idx], minlength=len(sizes))[gens]
            self.gen_ptr = np.zeros(len(mechs) + 1, dtype=np.int64)
            np.cumsum(n_gens[mechs], out=self.gen_ptr[1:])
            self.ent_ptr = np.zeros(len(gens) + 1, dtype=np.int64)
            np.cumsum(gen_counts, out=self.ent_ptr[1:])
            # The live entries of each generator are in take_idx in generator order already.
            index_dtype = np.int32 if nd + no <= np.iinfo(np.int32).max else np.int64
            self.ent_tgt = tgt.astype(index_dtype)
            val = ent_val[take_idx].astype(np.int64)
            if q % 2:
                self.nprime = np.uint64((-pow(q, -1, 1 << 32)) % (1 << 32))
                self.ent_val = ((val << 32) % q).astype(np.int64)
            else:
                self.nprime = np.uint64(0)
                self.ent_val = val
            counts = np.bincount(new_pos, minlength=len(mechs))
            self.cost = float(np.dot(p_sorted, counts + 2 + n_gens[mechs]) + len(starts) / _BLOCK)
            self.work_dtype = (np.uint8 if q <= 1 << 8 else np.uint16 if q <= 1 << 16 else np.uint32)

    def draw(self, stream, first: int, det, obs, bit_packed: bool) -> int:
        """
        Fills det and obs with the rows of blocks first, first + 1, ... of `stream` (a
        `sdim.dem._BlockStream`): bit-packed uint8 rows at q = 2 with `bit_packed`, one value per
        entry otherwise.  A last block of k < 256 rows gets the first k rows of the whole block.
        Every row is written.  Returns the block after the last one used.
        """
        from .dem import _SAMPLE_PARALLEL_WORK, _SAMPLE_TASKS_PER_THREAD, _run_tasks, _thread_count
        shots = det.shape[0]
        n_blocks = -(-shots // _BLOCK)
        if self.empty:
            det[...] = 0
            obs[...] = 0
            return first + n_blocks
        states = stream.states(first, n_blocks)
        n_threads = _thread_count() if n_blocks > 1 and shots * self.cost > _SAMPLE_PARALLEL_WORK else 1
        n_tasks = min(n_blocks, n_threads * _SAMPLE_TASKS_PER_THREAD) if n_threads > 1 else 1
        bounds = [n_blocks * i // n_tasks for i in range(n_tasks + 1)]
        nd, no = self.num_detectors, self.num_observables
        if self.dimension == 2:
            little = sys.byteorder == "little"
            byte_rows = (little and det.dtype == np.uint8 and obs.dtype == np.uint8 and det.flags.c_contiguous
                         and obs.flags.c_contiguous)
            tab_info, tab_keep, tab_alias, tab_coef = self.tables

            def task(i):
                _walk_bits(bounds[i], bounds[i + 1], states, self.bin_ptr, self.bin_inv, self.bin_kind,
                           self.bin_rank, self.thr, self.ent_ptr, self.ent, self.gshift, self.tab_of, tab_info,
                           tab_keep, tab_alias, tab_coef, nd, no, det, obs, bool(bit_packed), little, byte_rows)
        else:
            tab_info, tab_keep, tab_alias, tab_coef = self.tables

            def task(i):
                buf = np.zeros((_BLOCK, nd + no), dtype=self.work_dtype)
                _walk_residues(bounds[i], bounds[i + 1], states, self.bin_ptr, self.bin_inv, self.bin_kind,
                               self.bin_rank, self.thr, self.gen_ptr, self.ent_ptr, self.ent_tgt, self.ent_val,
                               self.tab_of, tab_info, tab_keep, tab_alias, tab_coef, self.dimension, self.nprime,
                               nd, buf, det, obs)

        _run_tasks(task, n_tasks, n_threads)
        return first + n_blocks


def _generators_of(mechs, gen_ptr) -> np.ndarray:
    """The generators of the mechanisms `mechs`, in order, each mechanism's in order."""
    counts = gen_ptr[mechs + 1] - gen_ptr[mechs]
    starts = np.repeat(gen_ptr[mechs], counts)
    offsets = np.arange(int(counts.sum()), dtype=np.int64) - np.repeat(np.cumsum(counts) - counts, counts)
    return starts + offsets

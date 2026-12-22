#!/usr/bin/env bash
# Deletes the old branches of events555/sdim that the owner approved on 2026-12-22.
#
#   bash delete-old-branches.sh           shows what would be deleted, changes nothing
#   bash delete-old-branches.sh --delete  deletes
#
# Run it in any clone of events555/sdim with push rights. A branch is deleted only if its tip is still the SHA
# below. The 117 merged ones must be in main, and the 51 old work branches must be saved in the fork's branch
# finished-work-history first (parity-columns is not saved, since main has a clean copy of its work).
# Branches that are not part of the upgrade work stay: dem, quality, dev, shepherd and the Rust port.
# To bring a branch back: git push origin SHA:refs/heads/NAME
set -euo pipefail
REPO=${SDIM_REPO:-https://github.com/events555/sdim}
FORK=${SDIM_FORK:-https://github.com/Sohan100/sdim}
MAIN=1f34522a3257e42f2f9756ef9c8bcc5504f451c4
MODE=${1:-}
[ -z "$MODE" ] || [ "$MODE" = --delete ] || { echo "unknown option $MODE"; exit 2; }

merged() { cat <<'LIST'
890c9929df88bcbe74d1b1ebafbe774fb3f13bb0 assist-carried-product-wires
9654c5ffdb5365b3f10134d319777b9027bc9225 assist-decision-replay
97002e422fb7b48f416b5317482f11666e8e72de assist-decoder-short
d21b8a42861f20af4d433708a2da0509fed3f7a5 assist-example-wheel-lf
36b635b30dd3c003630afd633debede7791f8881 assist-feedback-loop
0db93339fc81116dcc68181dc6c735b290fbb784 assist-fidelity-replay
4d15a6ce0d8245584150e209438087971e063764 assist-frame-columns
56af8269213bf3771b99d976b1a90189a839614d assist-frame-owners
7e03932daabe14f263077ba6bdca649f8f14da6d assist-frame-phase
1e8629b8fa2b9b951e509943efea725eec503868 assist-independent-observables
2be44b2b8b85d094f1e58840a1847b31ec8d9875 assist-integrated-samplers
42c54ab6884218381a684771d8b74fcc954b534e assist-magic-direct-packed
c5d276bb37da4c0e1b88d77da1beb1103dc8e85e assist-magic-draw-count
4f2e17763e882cd4439a30bef01181257d026b6b assist-magic-gauges
f2f06879eb7ecb1537d3574da31884dad26012cb assist-magic-indexed-effects
37341bbfe8594e4e2f8d88d8074114d5e7ba33ec assist-magic-line-rows
19c9c6b0e0ac3bc9a2a9620853ffc4ecb7f8c582 assist-magic-net-rows
1082053e6c2ebf34a226d838173859bf70dba00f assist-magic-packing
82f82862210e90e6ffa41b1714ccbd9b295fa285 assist-magic-placement
c14274fdd7f4665f9e801f4292ed45296730610d assist-magic-product-basis
b4044f5d1d47b5bd60b931740dbd1a61d834e85f assist-magic-sparse-text
c30bf2cfca2725a910d9e4f3d0d2d85941c36e1d assist-magic-wide-rotations
5c58761b7f9cd444f8bbbb1c0b61ecc70a420614 assist-p-factor-once
60436f80f5f4f6dbfcb043d87cd00a616029aaa4 assist-pool-growth
155504642eb6ec64ddb33390d25a9c668bc492ab assist-pool-lazy
1c40f89384ef24303ec4ef354783ac2b36123991 assist-qubit-sweep
81ae8bc6bd466e3e92a5b2f5f364564a069d3e1b assist-record-single-slice
50c0b056962c748c76e047368444be0509dd4d89 assist-reference-shot
ef58763e68cf3a67c02208e8940eec2d745ee7c5 assist-release-shot-counts
ad31c14bd1f7cba0accb4afd1ebadcf2101002ea assist-sampling-gate
d916ae2a6d55028bf26eb8d48be507d912d97b1d assist-setup-callback
43c4739d42cf0e450559c840c979beafeb26e10f assist-speed-portability
38ec5203ed83e7331446774fcdd6b29d6b08431f assist-stim-emit-memory
6248069e368978523409b028d7a43cb00252ed85 assist-stim-flat
8d4ce3c822ae2f476a25c7057de42c98acfb5ef1 assist-stim-flat-read
e63ffe24db735210a44129f1e8e50c0598dee8bf assist-stim-flips
e43cf2ed17d4ffa1fa24202707b090e8c55e166d assist-stim-io-args
9586473cd9b0439a1ce30d5deebfe74b97ed45ca assist-stim-pauli-word-wheel
8d2bba4b2c11e0fc15c29478af36fe312688e86a assist-stim-plain-headers
a8776646dd31f12573cdd17d2f19ac8312c3e3ed assist-stim-targets
56ca6dafc995100179a262bb393c8b81e4a064ba assist-sweep-annotations
b01f7dfad54c00d6f21c80ff2cd02574f38658d9 assist-sweep-sparse
522f91df6d8ddbd2afbf4d8d4fadf9ecd91addeb assist-sweep-wide
63e26e160915c7ed651e21330b7f8038ff57dd5a assist-tableau-metadata
bb1cf40601e7a6f46f3cd1f15e8ca138e3cac5a8 assist-tiny-detector-exact
d304c2c839cefe77c0208b88d2395ce96437ee38 assist-wheel-stim-guide
4c8fe8b1a521869d01a4815f5a3092e8a5bcdbc0 assist-whole-workload
56047dd0b3aa5cf3f7d078e253688d591b5b7419 assist-xdem-axis-checks
15811b545f97d5f63235d6146d5d5b49ad62af8a assist-xdem-basis
d19c8236ffa0a5f2b40579cafea6bb3eb121d402 assist-xdem-batches
ca546fcb66cc8efa160290a104c2c1a4c065a690 assist-xdem-coins
37d57ba571f72a495bb6429521492736e5ba6c94 assist-xdem-columns
ca2757631335d6e962d5e90c4ade7fb66a5da68e assist-xdem-comments
401d656caa2fba575141bccebea31062644e1ea0 assist-xdem-compact-order
03860b5a12710ca5146be18df09cb0640abfd1c6 assist-xdem-compact-small
0c793f04eb0f9242d3c19326e6903d3bfe8f7a16 assist-xdem-constructed
933c5d67db9bc4eaf04a8dd3d9b9af3d9e198018 assist-xdem-count-workspace
f0ce3292a10bee5575ba4b8593863087b4b0d712 assist-xdem-eager-block
5961ba39b1e809704e5722320eeae67d002b9a85 assist-xdem-fields
8ade6855b86ec6fca69b012176a21d2a907358b6 assist-xdem-fired
090a2a8d827db8ba571ebc9c46b31da62c54e4f8 assist-xdem-first-read-gc
92ff30c9a01caf841afc1b4b46cf54469582a31d assist-xdem-full
73352adaa47ae54cdb2d56f9c78da566e9081d08 assist-xdem-groups
8eac89a1a655dd8dcca659947fb6dee164e16a55 assist-xdem-index
8df8ec969e8eb5cbf2c8988c7464603312b42677 assist-xdem-indices
7dac3503324c7b20b9e9bbbfaf0dfd57aa1a152c assist-xdem-leading
90aee7446057697e6fd971111d356193b825d246 assist-xdem-masks
f7ef4f13e381281b18cfa357997350fd075c3b8f assist-xdem-mixed-io
907954649cdc1b2d6284fdcd66f24d9326532f9d assist-xdem-odd
1e16198b600363a287dd0cfc273e74d814650627 assist-xdem-odd-reuse
1b08a0db36e490eab205f4f2fe1d09b0a2e78b4b assist-xdem-operator-checks
70986972f309a6ef8d2f14b92387c598d5267cb5 assist-xdem-ordered
9e3e2f4d3eea2784e7878e15df79b01213d1fac0 assist-xdem-packed
b3a3c8eac74bfc030cd7bd32aaa8da583d40a6e3 assist-xdem-packed-ranges
ba6f767d10301cd5fbe846aea9d33aaf70a864a4 assist-xdem-pivots
a641381484f5ca574e06efd04e64bf47d7f4ad8a assist-xdem-plain
7f8382da1e7ec038059d0fec0112c4ad7d889dd6 assist-xdem-plain-order
b7c9a42ea88d137fa195613710a2a767da2fd0e1 assist-xdem-position
2bb8ec5b8609b227b8d63f273e71f2446b29f4a1 assist-xdem-prefix
7b73ff3b0ad245fdc94e6e9d2ba83e520f9152a6 assist-xdem-ranges
8b2c6d5005f7308e800c847ef627452bc2f2d105 assist-xdem-reader
3c5a1d0041478a733e3d248764132e0091e48f6d assist-xdem-readout-sizes
efce35da38f6e7faa3896150ba31f4ba94a1ceef assist-xdem-reuse
0fd44994e8dbaf1779fba956251967ee486a9864 assist-xdem-sampler
dd42c6d67b9777004b9848b51cfeb4e3985cb3fd assist-xdem-scatter
c5b8579e90a80f37d65ff151d57b40b9724eefa3 assist-xdem-short
fd68abe87987aff29546b59ba85532937788671a assist-xdem-short-repeats
436cfe0bad4eadd7c4bede9a90c418bd1787d189 assist-xdem-snapshot
d5c05cc45d1a47669e9fcca4aa2e876a06c9aa97 assist-xdem-sorted-keys
3c9a253c41067eeca6de949a30a642abcda503ee assist-xdem-special-edits
add037070596a90cd8f0470da55ff37289e02ad8 assist-xdem-stim-read
330cde9d3432399b432d1275c98ef03e669fb04f assist-xdem-utf-order
1f34522a3257e42f2f9756ef9c8bcc5504f451c4 fix-cached-kernel-names
06f605a460100a040220a667578e28d2b45fdc4c lead-cli
bcf90fdf43d776e7c660dd0835458bf9a4771a1e lead-fixes
5f31503d4da4b0c2a8029b1bae758ab20f1bf09b magic-parity
f6d65e7e14592f39dba805569a2e27ab78fde764 magic-weight-fixes
c935fbe6c120faa742f4f33ef2a2c59cfa6eb92c parity-attempts
3b46995031222424c2f1ba4c1f5843393917d2b3 parity-ch-tpp
2effc007480432deb13b2dbd1d6d8b62ed2066c6 parity-corrections
a16bf7355d079b38a337edebc34c1da9ea1a5286 parity-decoder-model
bcf90fdf43d776e7c660dd0835458bf9a4771a1e parity-docs
51c82d244b84a06e1e3b8923cbd75d07ababb34b parity-output-state
d0e1763330718d9f2ed33062621e97af977b963d parity-qubit-t
cf0d2131691947c23e74e96c0921c46f49867c30 review-magic-io
190b409d0b8babf2633914cc9af5ae06ee2a3bb6 ship-fix-dem
d70908efd886c29d34752b4cb9536adabba91689 ship-fix-deps
beca853c83d4d6cb14a3d7502989b3db40b91267 ship-fix-lead
255e188420b2dd0291d799d96e5779ea93f44605 ship-fix-native
9f13898d6371f9611fa5fcc0ec83ae56e487b79a ship-fix-shepherd-packaging
697a1d13e16e35bd3593fe1aff27c1511087b0b3 speed-first-calls
1abc4dba380ac197d7bd0707ad461863330aab7f speed-first-calls-2
e363cec1d4eb3bfe57d9f9010cbaf4fdf63086a3 speed-frame-setup
3a26748c2070b0c4174bc3f820a141699abdaa47 speed-output-pool
508b6e109a1b37beb905ac331bed65c3ba2e6d48 speed-tableau
a3daa1093c02f2bf034d3eb614599da937ad3675 speed-xtim
90e319ded31954c589ec5f55d6d0a569963f5f54 wp7-release-2.0
LIST
}
old() { cat <<'LIST'
0af7cf762e48e356b6e5fbbf85d85b6dcfd720a5 assist-dem-bounded-exact
5457040080a0e882a0173d868c6e02dffe6a60fa assist-dem-pair
0995629df428a030f7477f168e711f37f0c15dd9 assist-dem-count
d0e96f5fe5db8835c4b5b2b374a5a926aed6c9ca assist-dem-serial
627acf98441305b9adb6798d1f7e801149c6fb27 assist-dem-responses
3ecc05aba4797228e295c90ca09bf49dc2d474bb assist-dem-binary-lines
af06e6885b9bfeea40a89a23db066115d5d189e6 assist-dem-columns
e186c9bec77ed2a9e779676bd8f933cfb88bccb5 assist-dem-small-ints
962e8d13204af21b8249007743a87720679390e7 assist-dem-alignment
d8f80333144bbe8f6d5a0260d09139dca31a1d08 assist-dem-direct-plan
bc57b732e18e03885e46522e71306c0bc3f283ac assist-dem-import
9d27a2b6fc88cdd2e5ec8e00859cc054c806de8a assist-dem-width-limit
75d084c45d73676684e0fa8a13457ddc6effb218 assist-dem-output-rows
c8cce4f39552b5be8451f312079de789808302ba speed-dem-sampler
0d64aa29d14f1e77e5e5ab5d3bf797e33818c469 assist-frame-layout
fe757be2939e7fa047f8ed46a414c9d91196af24 assist-frame-windows
141914cb6027020c3720a0b5b3a2a9498100760d assist-frame-table-workspace
cf7a7746e4842fd7803cd49eb8d357c27cbbd526 assist-frame-batch
9acc299251366b2bb5564baa652163754b404d0d assist-frame-runs
981de556b88637cbc5486a8a75ce3665c41dbe84 assist-frame-cdf
c8e4ade1f8662ddcee37c9af23e16b1b9d627da7 assist-frame-reference-records
a3434678a3e78c58ae3274fdb90e461e97907997 assist-frame-stream-lines
cf3dbfcdb67e1922f60653d36bee73198366f368 assist-frame-warm
f9824d715630083343ea2b53e3001218e43e9a91 assist-frame-chain-kernels
9ab733d19dbcbe2d31a302dbd2f825046d521599 assist-frame-event-kernels
7be121b734636a46d1000fa1995b0bff4b9d28fd assist-frame-packed-kernels
6de8dc4d7fd21a2010750b335cbc5cb7a162a284 assist-frame-scan
9b56803b4998d12c50c8d0fc67861b11f86a542a assist-frame-rates
a9e1fe6f71062a8ef84dfd3b6ac4ff8bd714744e assist-frame-split-keys
b139de9a5ca9f549096ba52ff19c9f50910fb933 assist-frame-chain-storage
fe3240fffb04b054a7c2b2055694aea702cacedc assist-frame-snapshot
91e0f0ccc2939bf923fd87cca16dabd3a3ca6116 assist-frame-empty
dabd4d8bed7282ba95bb1cc74f2d9a0896624dfa assist-frame-tables
d65e9dc15a876c0fcbdce1d1a4a5dd45ec7edf61 assist-frame-gaps
8257b8b329760dece0d2cd350a2b3b2dc72b8fe5 speed-frame-sampler
44d5af95d2e60062da83f9db4d3a2bc6405a6b2c assist-chain-dispatch
586ceab25fd55349934309198a504972ec097a5e assist-params-match
67f669d80fa842d791488cb698151deb88489b98 assist-raw-q2
7c7a92df1a38c0f78c6fe850a15963033b959380 assist-tableau-runner-kernels
c098c170e1d771e938d6139260f36c2f0ff9e0f0 assist-legacy-prob-dist
fd8f6d3d10e66414c7c436d07382a61e75efb7b4 assist-fused-qudit-benchmark
b0ec49fa6d61b139b1df77c5cf278f8138865fbf assist-qudit-event-probe
193eb4840bf6e45aa0ef071e9ce7aad0ba69c7af parity-accepted-class
605688896a2fd0e88e5e1288b039dd3dce1c314b parity-gates
5e188374cc439c767abe5ecce99b5cb5dcf2eba9 review-magic-xdem
0b20845214da069c8e7cdd42e2df118d672f4fdf review-qubit-t
4c82452c889d04c02cba7ab72ca003e2da406d42 review-section20
4163d2704e172877fa983e0a35925d47fd6ae294 speed-magic-port
0c289a9f88c617222c07d23a6a057291a22c0aec parity-columns
71faaafa79489752ceca4349e0b54102b7c9c1de parity-columns-2
186fe3fe7a665542a18ba4487ee20ad4005540d8 review-columns
LIST
}

git fetch -q "$REPO" '+refs/heads/*:refs/old-branches/*'
git merge-base --is-ancestor "$MAIN" refs/old-branches/main
live=$(git ls-remote --heads "$REPO")
todo=()

add() {  # sha name
  case "$2" in main|dev|dem|quality|shepherd|bug-fixes|claude/*|dependabot/*|upgrades-2.1) echo "protected, skipped: $2"; return;; esac
  if ! grep -qE "^$1[[:space:]]+refs/heads/$2\$" <<<"$live"; then echo "gone or moved, skipped: $2"; return; fi
  todo+=("$1 $2")
}

while read -r sha name; do
  if git merge-base --is-ancestor "$sha" "$MAIN"; then add "$sha" "$name"; else echo "not in main, skipped: $name"; fi
done < <(merged)
echo "merged branches to delete: ${#todo[@]} of 117"

before=${#todo[@]}
if git fetch -q "$FORK" '+refs/heads/finished-work-history:refs/old-branches-saved' 2>/dev/null; then
  while read -r sha name; do
    if [ "$name" = parity-columns ] || git merge-base --is-ancestor "$sha" refs/old-branches-saved; then add "$sha" "$name"
    else echo "not saved in the fork, skipped: $name"; fi
  done < <(old)
else
  echo "the fork has no branch finished-work-history yet, so the old work branches stay"
fi
echo "old work branches to delete: $(( ${#todo[@]} - before )) of 51"

if [ "$MODE" != --delete ]; then
  for item in ${todo[@]+"${todo[@]}"}; do echo "  $item"; done
  echo "Nothing was changed. Run again with --delete to delete the ${#todo[@]} branches above."; exit 0
fi
for ((i = 0; i < ${#todo[@]}; i += 20)); do
  args=(); refs=()
  for item in "${todo[@]:i:20}"; do
    args+=("--force-with-lease=refs/heads/${item#* }:${item%% *}"); refs+=(":refs/heads/${item#* }")
  done
  git -c push.negotiate=false push -q "${args[@]}" "$REPO" "${refs[@]}"
  echo "deleted $(( i + ${#refs[@]} )) of ${#todo[@]}"
done
echo "branches left:"; git ls-remote --heads "$REPO" | sed 's,.*refs/heads/,  ,'

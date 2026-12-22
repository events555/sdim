# Notice for the files in this directory

The circuits `xdem/*.stim` are the example circuits of xtim (https://github.com/ikim-quantum/xtim, commit
112136dcacde6f0d49e66dfce5e0a5c27a25f0f0, `examples/xdem/`). Every `.xdem` and `.json` file here is output of
xtim, written by the `make_*.py` script next to it. xtim is distributed under the MIT license below. Four of the
circuits come from other authors and keep their own licenses, as the next two sections say. The header of each one
names its source and lists the changes xtim made. sdim changed nothing in them.

These files are test data. No sdim wheel or source distribution contains them.

## SOFT (Apache License 2.0)

Li, H. et al., "SOFT: Simulating quantum fault tolerance" (2025), https://github.com/haoliri0/SOFT, file
`magic_state_cultivation/circuits/circuit_d5_p0.005.stim`. Licensed under the Apache License, Version 2.0, whose text
is in `LICENSE-APACHE-2.0.txt` in this directory.

- `xdem/color5_cultivation.stim`, modified by xtim
- `xdem/color5_cultivation.xdem` and the `color5_cultivation` entries of the `.json` files, computed from it

## Magic state cultivation data (CC BY 4.0)

Gidney, C., Jones, C. and Shutty, N., data for "Magic state cultivation: growing T states as cheap as CNOT gates",
Zenodo, https://doi.org/10.5281/zenodo.13777072. Licensed under the Creative Commons Attribution 4.0 International
license, https://creativecommons.org/licenses/by/4.0/.

- `xdem/cultivation_d3_faithful.stim`, `xdem/cultivation_d3_rate.stim` and `xdem/cultivation_d5.stim`, adapted by xtim
- the `.xdem` files of the same names and the entries under these names in the `.json` files, computed from them

## xtim (MIT License)

```
MIT License

Copyright (c) 2026 Isaac Kim

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

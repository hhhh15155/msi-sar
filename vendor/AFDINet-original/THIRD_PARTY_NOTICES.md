# Third-Party Notices

## SSRS / RS3Mamba VMamba encoder

`model/swin_umamba.py` is adapted from the `RS3Mamba/model/SwinUMamba.py`
implementation in [sstary/SSRS](https://github.com/sstary/SSRS), originally
published in commit
[`d6efd2f`](https://github.com/sstary/SSRS/commit/d6efd2f60c98da10bedf3fc5cc7aafcf0ccf254d).
The upstream project added its Apache License 2.0 file in the immediately
following commit
[`b0a8701`](https://github.com/sstary/SSRS/commit/b0a870147cd849f92ce56fb5134aab2fd7bd47e2)
and remains distributed under that license. The copy of Apache License 2.0 at
the root of this repository applies to the adaptation.

The released file has been reduced to the encoder components required by
AFDINet and integrated with the optical-SAR model. SSRS in turn acknowledges
the [VMamba](https://github.com/MzeroMiko/VMamba) and
[Swin-UMamba](https://github.com/JiarunLiu/Swin-UMamba) projects.

The selective-scan and visual state-space components trace to VMamba, which is
distributed under the following MIT license:

> MIT License
>
> Copyright (c) 2024 MzeroMiko
>
> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to deal
> in the Software without restriction, including without limitation the rights
> to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all
> copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
> SOFTWARE.

## Installed dependencies

Packages listed in `requirements.txt` are installed separately and retain
their own copyright notices and license terms. They are not redistributed in
this repository.

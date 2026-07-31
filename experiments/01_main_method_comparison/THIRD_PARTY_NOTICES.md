# Third-Party Notices

This release contains original integration code under the accompanying MIT
License and method adapters derived from the cited algorithms and verified
experiment implementations. Third-party rights are preserved; the release
license does not relicense third-party material.

## Graph of Thoughts

The Graph of Thoughts adapter follows the Graph of Thoughts algorithm and was
checked against upstream commit
`3d9d9dbd8937d47a4441f681b8b40e3c5b054f16`. The upstream project is licensed
under the BSD-3-Clause license.

Copyright (c) the Graph of Thoughts contributors.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice,
   this list of conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.
3. Neither the name of the copyright holder nor the names of its contributors
   may be used to endorse or promote products derived from this software
   without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.

## RankedVotingSC

The RankedVotingSC adapter was checked against the official implementation at
commit `f5bb1c1afcee31d2156ca68d441d47ee52c70f18`, which is distributed under the
MIT License. Original notice: Copyright (c) 2025 szu-tera.

## Debate-or-Vote

The Debate-or-Vote adapter was checked against the official implementation at
commit `82c929ea773d534cfb3fb0ddc4b7d14d245ab549`. That repository declares the
MIT License.

## Self-Refine

The Self-Refine adapter is an experiment-specific implementation of the
published iterative feedback and refinement procedure. No third-party source
file is copied verbatim into this adapter.

## EviScale

The EviScale adapter is a release bridge to the frozen EviScale core included
in the same repository. The bridge does not replace or simplify the core
method.

## Self-Consistency

The Self-Consistency adapter is the project visual-MCQ adaptation of the
sampling-and-voting procedure described by Wang et al. (ICLR 2023). It uses
zero-shot visual reasoning paths rather than claiming exact reproduction of
the original task-specific prompts.

## Multi-Agent Debate

The Multi-Agent Debate adapter follows the three-agent, two-round debate
procedure described by Du et al. (2023), repeated for five complete trials in
the frozen paper protocol. No third-party source file is copied verbatim.

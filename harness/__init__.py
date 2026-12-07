# Copyright 2026 Anthropic PBC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""A small stand-alone runner for the experiments in this repository.

It holds one conversation per assistant with the Anthropic API and drives a simulated world through
one of two loops. A seat is one assistant's place in a world, a look-in is one moment at which the
world wakes its assistants and shows each its screen, and an episode is one world played from start
to end.
"""

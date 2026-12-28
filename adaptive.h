// Part of dump1090, a Mode S message decoder for RTLSDR devices.
//
// adaptive.h: adaptive gain control prototypes
//
// Copyright (c) 2021 FlightAware, LLC
//
// This file is free software: you may copy, redistribute and/or modify it
// under the terms of the GNU General Public License as published by the
// Free Software Foundation, either version 2 of the License, or (at your
// option) any later version.
//
// This file is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program.  If not, see <http://www.gnu.org/licenses/>.

#ifndef ADAPTIVE_H
#define ADAPTIVE_H

#include <inttypes.h>

struct modesMessage;

void adaptive_init();
void adaptive_update(uint16_t *buf, unsigned length, struct modesMessage *decoded);

#ifdef DEMOD_2400X
// Adaptive gain with DEMOD_2400X: the power of each noise window (full scale = 1.0),
// then the number of new samples the windows were taken from
void adaptive_noise_window(double power);
void adaptive_noise_update(unsigned samples);
#endif

#endif

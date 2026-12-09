/*
 * Copyright 2026 Indonesia Chip Design Collaborative Center (ICDeC)
 * Author: Muhammad Faudzan Abdullah
 * SPDX-License-Identifier: Apache-2.0
 */

/* Stand-in for the accelerator driver, for building on a PC.

   Code generated for the accelerator includes systolic_drv.h and calls the
   driver, and neither the driver nor the accelerator exists on a PC. With
   this directory on the include path that include resolves here, and the
   call does the same multiply in plain C. */
#include "systolic_stub.h"

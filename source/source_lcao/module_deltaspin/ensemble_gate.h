#pragma once
// Single process, one fixed-ion SCF problem per executable invocation.
inline bool& ensemble_certified() { static bool valid=false; return valid; }

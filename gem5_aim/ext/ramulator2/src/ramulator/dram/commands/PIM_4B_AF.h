#ifndef RAMULATOR_DRAM_COMMANDS_PIM_4B_AF_H
#define RAMULATOR_DRAM_COMMANDS_PIM_4B_AF_H

#include "ramulator/dram/node.h"

namespace Ramulator::Cmd {

// gem5 processing-in-memory (PIM) command: 4-bank intra-bank-group activation function (AF_4BK_INTRA_BG).
// Issued directly by gem5's PIM sequencer: no preq, and not is_accessing, so the row
// policy never counts it.
template <class T>
struct PIM_4B_AF {
  static constexpr DRAMCommandMeta meta = {};
  static constexpr BankTarget bank_target = BankTarget::BankGroup;
};

}  // namespace Ramulator::Cmd

#endif  // RAMULATOR_DRAM_COMMANDS_PIM_4B_AF_H

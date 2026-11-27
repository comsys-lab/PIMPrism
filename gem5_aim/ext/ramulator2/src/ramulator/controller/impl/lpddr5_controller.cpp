#include "ramulator/base/base.h"
#include "ramulator/controller/impl/lpddr_controller_base.h"
#include "ramulator/dram/dram_spec.h"

namespace Ramulator {

class LPDDR5Controller final : public LPDDRControllerBase {
  RAMULATOR_REGISTER_IMPLEMENTATION_DERIVED(IController, LPDDR5Controller, LPDDRControllerBase, "LPDDR5")

 public:
  void init() override {
    LPDDRControllerBase::init();

    const auto& spec = *m_device.m_spec;
    m_cmd_act1 = spec.get_command_id("ACT1");
    m_cmd_act2 = spec.get_command_id("ACT2");
    m_cmd_cas_rd = spec.get_command_id("CAS_RD");
    m_cmd_cas_wr = spec.get_command_id("CAS_WR");
    m_cmd_rd = spec.get_command_id("RD");
    m_cmd_wr = spec.get_command_id("WR");
    m_cmd_rda = spec.get_command_id("RDA");
    m_cmd_wra = spec.get_command_id("WRA");
    // gem5 (README.gem5 change 8): non-bank PIM commands, on LPDDR5_PIM only.
    if (spec.has_command("PIM_GB_RD")) {
      m_cmd_pim_gb_rd = spec.get_command_id("PIM_GB_RD");
      m_cmd_pim_gb_wr = spec.get_command_id("PIM_GB_WR");
      m_cmd_pim_reg_rd = spec.get_command_id("PIM_REG_RD");
      m_cmd_pim_reg_wr = spec.get_command_id("PIM_REG_WR");
      // gem5 (README.gem5 change 18): the PIM ACT-2 commands and the activating state.
      m_cmd_pim_act2 = spec.get_command_id("ACTsb2");
      m_cmd_pim_actab2 = spec.get_command_id("ACTab2");
      m_state_activating = spec.get_state_id("Activating");
    }

    m_nAAD = spec.get_timing_value("nAAD");
    m_read_latency = spec.get_timing_value("nCL");
    m_write_latency = spec.get_timing_value("nCWL");
    m_burst_cycles = spec.get_timing_value("nBL_max");
    m_nWCKPST = spec.get_timing_value("nWCKPST");
    m_cas_deadline_guard = 1;
  }
};

}  // namespace Ramulator

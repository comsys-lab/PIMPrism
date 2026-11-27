#include "dram/AiM_dram.h"
#include "dram/AiM_lambdas.h"

DECLARE_DEBUG_FLAG(AiMUnified)

namespace Ramulator {

ENABLE_DEBUG_FLAG(AiMUnified)

class AiM_Unified : public IDRAM, public Implementation {
  RAMULATOR_REGISTER_IMPLEMENTATION(IDRAM, AiM_Unified, "AiM_Unified", "Unified AiM Device Model")

  public:
    // the organization presets are gone.  Every value now comes from the
    // device's configuration file, so there is one place to read and one place to
    // change.  See configs/ndp_pim_lpddr5_aim.yaml.

    // nRCDRDMAC / nRCDRDAF / nRCDRDCP / nRCDWRCP / nRCDEWMUL are nRCD plus the AiM
    // compute overhead of that command. The overhead is a property of the AiM
    // datapath, not of the DRAM interface, so it is carried over from GDDR6-AiM in
    // *nanoseconds* and converted with this device's CK (caveat_on_todo_0824.md 5.6):
    //   MAC 10 ns, AF 25 ns, bank->GB 15 ns, GB->bank 10 ns, EWMUL 12.5 ns
    //   -> 15 + 8 / 15 + 20 / 15 + 12 / 15 + 8 / 10 at tCK = 1250 ps.
    // They were 56 / 86 / 66 / 48 / 25, i.e. the GDDR6 cycle counts copied verbatim,
    // which at this device's slower CK meant a 2.5x slower compute unit.
    //
    // nBL16 is the data-bus occupancy of one BL16 burst in CK cycles:
    //   BL16 / (rate * tCK_ps / 1e6) = 16 / 8 = 2 at 6400 MT/s with WCK:CK = 4:1.
    // It was 4, which is the BL16 duration in the 2:1 mode (CK 1.6 GHz) - inconsistent
    // with tCK_ps = 1250 and with m_internal_prefetch_size = 16 below.
    //
    // nRC is the row cycle time: opening a row, keeping it open for nRAS, then
    // precharging it for nRP. It cannot be smaller than nRAS + nRP. It was 30 with
    // nRAS = 34 and nRPpb = 15, which is physically impossible; both presets now
    // carry 34 + 15 = 49. The same 30 also sits in the non-AiM AiM_Unified.cpp
    // preset of this repository and is left untouched there.
    // the timing presets are gone for the same reason.  The nanosecond values
    // and their sources are in the configuration file.


  /************************************************
   *                Organization
   ***********************************************/   
    // LPDDR5-AiM and GDDR6-AiM prefetch 16, HBM3 prefetches 2, so this
    // cannot stay a compiled-in constant once one model serves all of them.
    // set_organization() reads the configuration value and re-publishes it.
    int m_internal_prefetch_size = 16;

    /* One of the four places the three devices genuinely differ.
     * LPDDR5-AiM sends a WCK2CK sync command (CASRD / CASWR) before a column
     * command that drives the DQ pins, and holds the rank synced for a while
     * afterwards.  GDDR6-AiM has no such command.  Read from the configuration
     * file so the difference is a value, not a second device model. */
    bool m_cas_sync = true;

    /* LPDDR5-AiM splits an activate into two command packets, ACT-1
     * carrying part of the row address and ACT-2 completing the open; GDDR6-AiM and
     * HBM3-AiM send one.  With act_phases = 1 the "-1" command opens the row on its
     * own, the "-2" command is never issued, and the bank never passes through
     * "Pre-Opened".  The command names stay LPDDR5-AiM's either way. */
    int m_act_phases = 2;
    int m_open_state = -1;      // "Pre-Opened" with two phases, "Opened" with one

    /* Whether two ranks share the DQ pins.  On LPDDR5-AiM and GDDR6-AiM they
     * do, and the three sibling-rank column constraints further down model the shared
     * bus.  HBM3-AiM maps a pseudo channel onto the rank level, and JESD238B.01 3.1.2
     * gives each pseudo channel its own 32 DQ (DWORD0 and DWORD1), so those three
     * constraints do not exist between them -- they would hold a column command for
     * nBL16 + nCS after one to the other pseudo channel, and nCL + nBL16 + nCS - nCWL
     * on a write followed by a read, which is 18 CK at this device's values.
     * Default true: a device that does not name the entry keeps its behaviour. */
    bool m_rank_shares_dq = true;
    int m_mac_passes = 1;
    std::vector<std::vector<Clk_t>> m_mac_ready_clk;

    inline static constexpr ImplDef m_levels = {
      "channel", "rank", "bankgroup", "bank", "row", "column",    
    };


  /************************************************
   *             Requests & Commands
   ***********************************************/
    inline static constexpr ImplDef m_commands = {
      "ACT-1",  "ACT-2",
      "PRE",    "PREA",
      // WCK2CK Sync
      "CASRD",  "CASWR",
      "RD16",   "WR16",   "RD16A",   "WR16A",
      "REFab",  "REFpb",  "REFab_end",  "REFp2b",
      "RFMab",  "RFMpb",
      // Single-bank AiM commands leverage the conventional RD, WR, etc.
      "MACSB", "AFSB", "RDCP", "WRCP",
      // Multi-bank AiM commands
      "ACT4_BG-1", "ACT4_BG-2", "PRE4_BG",
      "MAC4B_INTRA", "AF4B_INTRA", "EWMUL", "EWADD",
      // TODO: 4-bank commands for inter-bank group
      // "ACT4_BKS-1", "ACTAF4_BKS-1", "ACT4_BKS-1", "ACTAF4_BKS-1", "PRE4_BKS",
      // "CASRD4B_INTER", "CASWR4B_INTER",
      // "MAC4B_INTER", "AF4B_INTER",
      "ACT16-1", "ACT16-2",
      "MACAB", "AFAB", "WRAFLUT", "WRBK",
      // No-bank AiM commands
      "WRGB", "WRMAC", "WRBIAS", "RDMAC", "RDAF",
      "TMOD",
    };

    inline static const ImplLUT m_command_addressing_level = LUT (
      m_commands, m_levels, {
        {"ACT-1", "row"},    {"ACT-2",  "row"},
        {"PRE",   "bank"},   {"PREA",   "rank"},
        {"CASRD", "rank"},   {"CASWR",  "rank"},
        {"RD16",  "column"}, {"WR16",   "column"}, {"RD16A", "column"}, {"WR16A", "column"},
        {"REFab", "rank"},   {"REFpb",  "rank"},   {"REFab_end", "rank"},  {"REFp2b", "rank"},
        {"RFMab", "rank"},   {"RFMpb",  "rank"},
        // Single-bank AiM commands
        {"MACSB", "column"}, {"AFSB", "column"}, {"RDCP", "column"}, {"WRCP", "column"},
        // Multi-bank AiM commands
        {"ACT4_BG-1", "row"}, {"ACT4_BG-2", "row"}, {"PRE4_BG", "bank"},
        {"MAC4B_INTRA", "column"}, {"AF4B_INTRA", "column"}, {"EWMUL", "column"}, {"EWADD", "column"},
        // TODO: 4-bank commands for inter-bank group
        // {"ACT4_BKS-1", "row"}, {"ACTAF4_BKS-1", "row"}, {"ACT4_BKS-2", "row"}, {"ACTAF4_BKS-2", "row"}, {"PRE4_BKS", "bank"},
        // {"CASRD4B_INTER", "rank"}, {"CASWR4B_INTER",  "rank"},
        // {"MAC4B_INTER", "column"}, {"AF4B_INTER", "column"},
        {"ACT16-1", "row"},  {"ACT16-2", "row"},
        {"MACAB", "column"}, {"AFAB", "column"}, {"WRAFLUT", "row"},  {"WRBK", "column"},
        // No-bank AiM commands
        {"WRGB", "channel"}, {"WRMAC", "bank"}, {"WRBIAS", "bank"},
        {"RDMAC", "bank"}, {"RDAF", "bank"},
        {"TMOD", "channel"},
      }
    );

    inline static const ImplLUT m_command_action_scope = LUT (
      m_commands, m_levels, {
        {"ACT-1", "row"},    {"ACT-2",  "row"},
        {"PRE",   "bank"},   {"PREA",   "rank"},
        {"CASRD", "rank"},   {"CASWR",  "rank"},
        {"RD16",  "column"}, {"WR16",   "column"}, {"RD16A", "column"}, {"WR16A", "column"},
        {"REFab", "rank"},   {"REFpb",  "rank"},   {"REFab_end", "rank"},  {"REFp2b", "rank"},
        {"RFMab", "rank"},   {"RFMpb",  "rank"},
        // Single-bank AiM commands
        {"MACSB", "column"}, {"AFSB", "column"}, {"RDCP", "column"}, {"WRCP", "column"},
        // 4-bank commands for intra-bank group
        {"ACT4_BG-1", "bankgroup"}, {"ACT4_BG-2", "bankgroup"}, {"PRE4_BG", "bankgroup"},
        {"MAC4B_INTRA", "bankgroup"}, {"AF4B_INTRA", "bankgroup"}, {"EWMUL", "bankgroup"}, {"EWADD", "bankgroup"},
        // TODO: 4-bank commands for inter-bank group
        // {"ACT4_BKS-1", "bank"}, {"ACTAF4_BKS-1", "bank"}, {"ACT4_BKS-2", "bank"}, {"ACTAF4_BKS-2", "bank"}, {"PRE4_BKS", "bank"},
        // {"CASRD4B_INTER", "rank"}, {"CASWR4B_INTER",  "rank"},
        // {"MAC4B_INTER", "bank"}, {"AF4B_INTER", "bank"}, {"EWMUL", "bank"}, {"EWADD", "bank"},
        // all-bank commands
        {"ACT16-1", "rank"}, {"ACT16-2", "rank"},
        {"MACAB", "rank"}, {"AFAB", "rank"}, {"WRAFLUT", "rank"}, {"WRBK", "rank"},
        // No-bank AiM commands
        {"WRGB", "rank"}, {"WRMAC", "rank"}, {"WRBIAS", "rank"},
        {"RDMAC", "rank"}, {"RDAF", "rank"},
        {"TMOD", "channel"},
      }
    );

    inline static const ImplLUT m_command_meta = LUT<DRAMCommandMeta> (
      m_commands, {
                // open?   close?   access?  refresh?
        {"ACT-1", {false,  false,   false,   false}},
        {"ACT-2", {true,   false,   false,   false}},
        {"PRE",   {false,  true,    false,   false}},
        {"PREA",  {false,  true,    false,   false}},
        {"CASRD", {false,  false,   false,   false}},
        {"CASWR", {false,  false,   false,   false}},
        {"RD16",  {false,  false,   true,    false}},
        {"WR16",  {false,  false,   true,    false}},
        {"RD16A", {false,  true,    true,    false}},
        {"WR16A", {false,  true,    true,    false}},
        {"REFab", {false,  false,   false,   true }},
        {"REFab_end", {false,  true,    false,   false}},
        {"REFpb", {false,  false,   false,   true }},
        {"REFp2b", {false, false,   false,   true }},
        {"RFMab", {false,  false,   false,   true }},
        {"RFMpb", {false,  false,   false,   true }},
        // Single-bank AiM commands
        {"MACSB", {false,  false,   true,    false}},
        {"AFSB",  {false,  false,   true,    false}},
        {"RDCP",  {false,  false,   true,    false}},
        {"WRCP",  {false,  false,   true,    false}},
        // Multi-bank AiM commands
        {"ACT4_BG-1",     {false,   false,   false,   false}},
        {"ACT4_BG-2",     {true,   false,   false,   false}},
        {"PRE4_BG",       {false,  true,    false,   false}},
        {"MAC4B_INTRA",   {false,  false,   true,    false}},
        {"AF4B_INTRA" ,   {false,  false,   true,    false}},
        {"EWMUL",         {false,  false,   true,    false}},
        {"EWADD",         {false,  false,   true,    false}},
        // TODO: 4-bank commands for inter-bank group
        // {"ACT4_BKS" ,   {true,  false,    false,   false}},
        // {"ACTAF4_BKS" ,   {true,  false,    false,   false}},
        // {"PRE4_BKS" ,   {false,  true,    false,   false}},
        // {"MAC4B_INTER" ,   {false,  false,    true,   false}},
        // {"AF4B_INTER" ,   {false,  false,    true,   false}},
        {"ACT16-1",   {false,   false,   false,   false}},
        {"ACT16-2",   {true,   false,   false,   false}},
        {"MACAB",   {false,  false,   true,    false}},
        {"AFAB" ,   {false,  false,   true,    false}},
        {"WRAFLUT", {false,  true,    true,    false}},
        {"WRBK",    {false,  false,   true,    false}},
        // AiM DMA commands
        {"WRGB",    {false,  false,   false,   false}},
        {"WRMAC",   {false,  false,   false,   false}},
        {"WRBIAS",  {false,  false,   false,   false}},
        {"RDMAC",   {false,  false,   false,   false}},
        {"RDAF",    {false,  false,   false,   false}},
        {"TMOD",    {false,  false,   false,   false}},
      }
    );

    inline static constexpr ImplDef m_requests = {
      "read16", "write16",
      "all-bank-refresh", "per-bank-refresh",
      "open-row", "close-row"
    };

    inline static const ImplLUT m_request_translations = LUT (
      m_requests, m_commands, {
        {"read16", "RD16"}, {"write16", "WR16"},
        {"all-bank-refresh", "REFab"}, {"per-bank-refresh", "REFpb"},
        {"open-row", "ACT-2"}, {"close-row", "PRE"}
      }
    );

    inline static constexpr ImplDef m_aim_req = {
      // Single-bank AiM commands
      "MAC_SBK", "AF_SBK", "COPY_BKGB", "COPY_GBBK",
      // Multi-bank AiM commands
      "MAC_4BK_INTRA_BG", "AF_4BK_INTRA_BG", "EWMUL", "EWADD",
      // TODO: 4-bank commands for inter-bank group
      // "MAC_4BK_INTER_BG", "AF_4BK_INTER_BG",
      "MAC_ABK", "AF_ABK", "WR_AFLUT", "WR_BK",
      // AiM DMA commands
      "WR_GB", "WR_MAC", "WR_BIAS", "RD_MAC", "RD_AF",
    };

    inline static const ImplLUT m_aim_req_translation = LUT (
      m_aim_req, m_commands, {
        // Single-bank AiM commands
        {"MAC_SBK", "MACSB"}, {"AF_SBK", "AFSB"}, {"COPY_BKGB", "RDCP"}, {"COPY_GBBK", "WRCP"},
        // Multi-bank AiM commands
        {"MAC_4BK_INTRA_BG", "MAC4B_INTRA"}, {"AF_4BK_INTRA_BG", "AF4B_INTRA"}, {"EWMUL", "EWMUL"}, {"EWADD", "EWADD"}, 
        // TODO: 4-bank commands for inter-bank group
        // {"MAC_4BK_INTER_BG", "MAC4B_INTER"}, {"AF_4BK_INTER_BG", "AF4B_INTER"}, 
        {"MAC_ABK", "MACAB"}, {"AF_ABK", "AFAB"}, {"WR_AFLUT", "WRAFLUT"}, {"WR_BK", "WRBK"},
        // AiM DMA commands
        {"WR_GB", "WRGB"}, {"WR_MAC", "WRMAC"}, {"WR_BIAS", "WRBIAS"}, {"RD_MAC", "RDMAC"}, {"RD_AF", "RDAF"},
      }
    );
   
  /************************************************
   *                   Timing
   ***********************************************/
    // The canonical list is the finer-grained spelling of every name that
    // three devices spell differently, so a device that does not distinguish the two
    // writes the same value twice (LPDDR5-AiM: nRCDRD = nRCDWR = 15, nRTPS = nRTPL = 4,
    // nCCDS = nCCDL = 4, nRRDS = nRRDL = 4).  nREFISB, nRREFD and nRTW belong
    // to other devices only and carry 0 here -- no constraint in the table below reads
    // them on this device except REFpb -> ACT (nRREFD), which matches LPDDR5-AiM having
    // had no such constraint at all.
    inline static constexpr ImplDef m_timings = {
      "rate", 
      "nBL16", "nCL", "nRCDRD", "nRCDWR", "nRPab", "nRPpb", "nRAS", "nRC", "nWR",
      "nRTPS", "nRTPL", "nCWL",
      "nCCDS", "nCCDL",
      "nRRDS", "nRRDL",
      "nWTRS", "nWTRL",
      "nFAW",
      "nPPD",
      "nRFCab", "nRFCpb", "nREFI", "nREFISB",
      "nPBR2PBR", "nPBR2ACT", "nRREFD",
      "nCS",
      "nRTW",
      // the bus turnaround constant lifted out of the RD -> WR latency formula,
      // where LPDDR5-AiM had a literal 1 and GDDR6-AiM a literal 3.  Provisional name:
      // The choice is between a constant-only item and folding the whole
      // formula into nRTW to the HBM3-AiM step.
      "nBTA",
      // AiM
      "nRCDRDMAC", "nRCDRDAF", "nRCDRDCP", "nRCDWRCP", "nRCDEWMUL",
      "nCLREG", "nCLGB", "nCWLREG", "nCWLGB", "nWPRE", "nMODCH",
      "tCK_ps",
    };


  /************************************************
   *                 Node States
   ***********************************************/
    inline static constexpr ImplDef m_states = {
    //    ACT-1       ACT-2
       "Pre-Opened", "Opened", "Closed", "PowerUp", "N/A", "Refreshing"
    };

    inline static const ImplLUT m_init_states = LUT (
      m_levels, m_states, {
        {"channel",   "N/A"}, 
        {"rank",      "PowerUp"},
        {"bankgroup", "N/A"},
        {"bank",      "Closed"},
        {"row",       "Closed"},
        {"column",    "N/A"},
      }
    );

  public:
    struct Node : public DRAMNodeBase<AiM_Unified> {
      Clk_t m_final_synced_cycle = -1; // Extra CAS Sync command needed for RD/WR after this cycle
      Node(AiM_Unified* dram, Node* parent, int level, int id) : DRAMNodeBase<AiM_Unified>(dram, parent, level, id) {};
    };
    std::vector<Node*> m_channels;
    
    FuncMatrix<ActionFunc_t<Node>>  m_actions;
    FuncMatrix<PreqFunc_t<Node>>    m_preqs;
    FuncMatrix<RowhitFunc_t<Node>>  m_rowhits;
    FuncMatrix<RowopenFunc_t<Node>> m_rowopens;

  public:
    void tick() override {
      m_clk++;

      // Process future actions (e.g., REFab_end after nRFCab cycles)
      for (int i = m_future_actions.size() - 1; i >= 0; i--) {
        auto& future_action = m_future_actions[i];
        if (future_action.clk == m_clk) {
          int channel_id = future_action.addr_h[m_levels["channel"]];
          int rank_id = future_action.addr_h[m_levels["rank"]];

          DEBUG_LOG(AiMUnified, m_logger,
                    "[AiMulator: AiM_Unified tick()] EXECUTING future action: cmd={}, channel={}, rank={}, cycle={}",
                    m_commands(future_action), channel_id, rank_id, m_clk);

          m_channels[channel_id]->update_states(future_action.cmd, future_action.addr_h, m_clk);
          m_future_actions.erase(m_future_actions.begin() + i);
          
          DEBUG_LOG(AiMUnified, m_logger,
                    "[AiMulator: AiM_Unified tick()] Future action executed and removed. Remaining: {}",
                    m_future_actions.size());
        }
      }
    };

    void init() override {
      RAMULATOR_DECLARE_SPECS();
      m_cas_sync = param_group("model").param<bool>("cas_sync").default_val(true);
      m_act_phases = param_group("model").param<int>("act_phases").default_val(2);
      m_rank_shares_dq = param_group("model").param<bool>("rank_shares_dq").default_val(true);
      if (m_act_phases != 1 && m_act_phases != 2) {
        throw ConfigurationError("In \"{}\", act_phases must be 1 or 2, not {}!",
                                 get_name(), m_act_phases);
      }
      m_open_state = (m_act_phases == 1) ? m_states["Opened"] : m_states["Pre-Opened"];
      if (m_act_phases == 1) {
        /* m_command_meta and m_request_translations are compile-time tables, but
         * RAMULATOR_DECLARE_SPECS() above has just copied them into the interface,
         * and it is that copy the controller reads.  Move "this command opens a row"
         * onto the first phase: the controller uses it to decide that a request is
         * now waiting on an open row (AiM_controller.cpp:337). */
        IDRAM::m_command_meta("ACT-1").is_opening     = true;
        IDRAM::m_command_meta("ACT-2").is_opening     = false;
        IDRAM::m_command_meta("ACT4_BG-1").is_opening = true;
        IDRAM::m_command_meta("ACT4_BG-2").is_opening = false;
        IDRAM::m_command_meta("ACT16-1").is_opening   = true;
        IDRAM::m_command_meta("ACT16-2").is_opening   = false;
        IDRAM::m_request_translations("open-row")     = m_commands["ACT-1"];
      }
      set_organization();
      set_timing_vals();

      set_actions();
      set_preqs();
      set_rowhits();
      set_rowopens();
      
      create_nodes();

      auto existing_logger = Logging::get("AiM_Unified");
      if (existing_logger) { m_logger = existing_logger; }
      else { m_logger = Logging::create_logger("AiM_Unified"); }
      DEBUG_LOG(AiMUnified, m_logger, "AiM_Unified initialized!");
    };

    void issue_command(int command, const AddrHierarchy_t& addr_h) override {
      int channel_id = addr_h[m_levels["channel"]];
      m_channels[channel_id]->update_timing(command, addr_h, m_clk);
      m_channels[channel_id]->update_states(command, addr_h, m_clk);
      if (is_mac(command)) {
        auto [first, last] = mac_banks(command, addr_h);
        Clk_t ready = m_clk + m_mac_passes * m_timing_vals("nCCDL");
        for (int bank = first; bank < last; bank++) {
          m_mac_ready_clk[channel_id][bank] = ready;
        }
      }
      int bankgroup_id = addr_h[m_levels["bankgroup"]];
      /* addr_h["bank"] is the bank id *inside* its bankgroup, and a device may
       * have several ranks per channel (HBM3 pseudochannels). m_open_rows is
       * indexed by the flat bank id, so all three must be combined. Channel
       * level commands carry -1 for rank, which maps to rank 0. */
      int rank_id = (m_rank_level >= 0) ? addr_h[m_rank_level] : 0;
      if (rank_id < 0) { rank_id = 0; }
      int bankgroup_flat = rank_id * m_bankgroups_per_rank + bankgroup_id;
      int bank_id = bankgroup_flat * m_banks_per_bankgroup
                    + addr_h[m_levels["bank"]];
      /* All-bank precharge and all-bank activate act on a rank, not on a
       * channel, but m_open_rows is one word per channel and the two used to clear
       * and set the whole word. With one rank per channel the two scopes coincide,
       * which is why it never showed; at two ranks one rank's command would wipe the
       * other rank's record. This mask covers exactly the banks of rank_id. */
      uint64_t rank_mask = m_all_banks_mask;
      if (m_rank_level >= 0 && m_organization.count[m_rank_level] > 1) {
        int banks_per_rank = m_bankgroups_per_rank * m_banks_per_bankgroup;
        uint64_t bits = (banks_per_rank >= 64) ? ~(uint64_t)0
                                               : (((uint64_t)1 << banks_per_rank) - 1);
        rank_mask = bits << (rank_id * banks_per_rank);
      }
      switch (command)
      {
      case m_commands["PREA"]: {
        m_open_rows[channel_id] &= ~rank_mask;
        break;
      }
      case m_commands["PRE4_BG"]: {
        for (int bank_id_in_bg = bankgroup_flat * m_banks_per_bankgroup;
             bank_id_in_bg < (bankgroup_flat + 1) * m_banks_per_bankgroup; bank_id_in_bg++) {
          m_open_rows[channel_id] &= ~((uint64_t)1 << bank_id_in_bg);
        }
        break;
      }
      case m_commands["PRE"]:
      case m_commands["RD16A"]:
      case m_commands["WR16A"]: {
        m_open_rows[channel_id] &= ~((uint64_t)1 << bank_id);
        break;
      }
      case m_commands["ACT16-1"]:
        if (m_act_phases != 1) { break; }
        [[fallthrough]];
      case m_commands["ACT16-2"]: {
        m_open_rows[channel_id] |= rank_mask;
        break;
      }
      case m_commands["ACT4_BG-1"]:
        if (m_act_phases != 1) { break; }
        [[fallthrough]];
      case m_commands["ACT4_BG-2"]: {
        for (int bank_id_in_bg = bankgroup_flat * m_banks_per_bankgroup;
             bank_id_in_bg < (bankgroup_flat + 1) * m_banks_per_bankgroup; bank_id_in_bg++) {
          m_open_rows[channel_id] |= ((uint64_t)1 << bank_id_in_bg);
        }
        break;
      }
      case m_commands["ACT-1"]:
        if (m_act_phases != 1) { break; }
        [[fallthrough]];
      case m_commands["ACT-2"]: {
        m_open_rows[channel_id] |= ((uint64_t)1 << bank_id);
        break;
      }
      case m_commands["REFab"]: {
        // Schedule REFab_end to execute after nRFCab cycles
        Clk_t refab_end_cycle = m_clk + m_timing_vals("nRFCab") - 1;
        
        DEBUG_LOG(AiMUnified, m_logger,
                  "[AiMulator: AiM_Unified issue_command()] REFab issued at cycle={}. Scheduling REFab_end for cycle={}, (nRFCab={}), channel={}, rank={}",
                  m_clk, refab_end_cycle, m_timing_vals("nRFCab"), addr_h[m_levels["channel"]], addr_h[m_levels["rank"]]);
        
        m_future_actions.push_back({m_commands["REFab_end"], addr_h, m_clk + m_timing_vals("nRFCab") - 1});

        DEBUG_LOG(AiMUnified, m_logger,
                  "[AiMulator: AiM_Unified issue_command()] Future actions count after REFab: {}",
                  m_future_actions.size());
        break;
      }
      default:
        break;
      }
    };

    int get_preq_command(int command, const AddrHierarchy_t& addr_h) override {
      int channel_id = addr_h[m_levels["channel"]];
      return m_channels[channel_id]->get_preq_command(command, addr_h, m_clk);
    };

    bool check_ready(int command, const AddrHierarchy_t& addr_h) override {
      int channel_id = addr_h[m_levels["channel"]];
      if (is_mac(command)) {
        auto [first, last] = mac_banks(command, addr_h);
        for (int bank = first; bank < last; bank++) {
          if (m_clk < m_mac_ready_clk[channel_id][bank]) { return false; }
        }
      }
      return m_channels[channel_id]->check_ready(command, addr_h, m_clk);
    };

    bool check_rowbuffer_hit(int command, const AddrHierarchy_t& addr_h) override {
      int channel_id = addr_h[m_levels["channel"]];
      return m_channels[channel_id]->check_rowbuffer_hit(command, addr_h, m_clk);
    };
    
    bool check_node_open(int command, const AddrHierarchy_t& addr_h) override {
      int channel_id = addr_h[m_levels["channel"]];
      return m_channels[channel_id]->check_node_open(command, addr_h, m_clk);
    };

  private:
    bool is_mac(int command) const {
      return command == m_commands["MACSB"] ||
             command == m_commands["MAC4B_INTRA"] ||
             command == m_commands["MACAB"];
    }

    std::pair<int, int> mac_banks(int command, const AddrHierarchy_t& addr_h) const {
      int rank = (m_rank_level >= 0) ? addr_h[m_rank_level] : 0;
      int first = rank * m_bankgroups_per_rank * m_banks_per_bankgroup;
      int last = first + m_bankgroups_per_rank * m_banks_per_bankgroup;
      if (command != m_commands["MACAB"]) {
        first += addr_h[m_levels["bankgroup"]] * m_banks_per_bankgroup;
        last = first + m_banks_per_bankgroup;
        if (command != m_commands["MAC4B_INTRA"]) {
          first += addr_h[m_levels["bank"]];
          last = first + 1;
        }
      }
      return {first, last};
    }

    void set_organization() {
      // Channel width
      // 16 is what all three AiM devices use; the configuration file may say otherwise.
      m_channel_width = param_group("org").param<int>("channel_width").default_val(16);

      // init() runs RAMULATOR_DECLARE_SPECS() before this function, so the
      // interface copy has to be refreshed here after the configuration value is read.
      m_internal_prefetch_size = param_group("org").param<int>("prefetch_size").default_val(16);
      IDRAM::m_internal_prefetch_size = m_internal_prefetch_size;

      // Organization
      m_organization.count.resize(m_levels.size(), -1);

      if (auto dq = param_group("org").param<int>("dq").optional()) {
        m_organization.dq = *dq;
      }

      for (int i = 0; i < m_levels.size(); i++){
        auto level_name = m_levels(i);
        if (auto sz = param_group("org").param<int>(level_name).optional()) {
          m_organization.count[i] = *sz;
        }
      }

      if (auto density = param_group("org").param<int>("density").optional()) {
        m_organization.density = *density;
      }

      // Sanity check: is the calculated chip density the same as the provided one?
      size_t _density = size_t(m_organization.count[m_levels["rank"]]) *
                        size_t(m_organization.count[m_levels["bankgroup"]]) *
                        size_t(m_organization.count[m_levels["bank"]]) *
                        size_t(m_organization.count[m_levels["row"]]) *
                        size_t(m_organization.count[m_levels["column"]]) *
                        size_t(m_organization.dq);
      _density >>= 20;
      if (m_organization.density != _density) {
        throw ConfigurationError(
          "Calculated {} density {} Mb per channel does not equal the provided density "
          "{} Mb!  Density is defined per channel here, not per die -- the check "
          "multiplies rank, bankgroup, bank, row, column and DQ, and leaves channel out.", 
          get_name(),
          _density, 
          m_organization.density
        );
      }
    };

    void set_timing_vals() {
      m_timing_vals.resize(m_timings.size(), -1);
      m_timing_vals("nMODCH") = 0;
      m_command_latencies.resize(m_commands.size(), -1);

      // Transfer rate in MT/s.  Required: without a preset there is nothing else to
      // fall back on, and tCK_ps is derived from it when the file does not give one.
      if (auto rate = param_group("timing").param<int>("rate").optional()) {
        m_timing_vals("rate") = *rate;
      } else {
        throw ConfigurationError("In \"{}\", the transfer rate \"rate\" is not specified!", get_name());
      }
      // Two things kept tCK_ps out of reach of the configuration
      // file: the override loop further down stops one entry short of the end, and
      // the fallback below assumes command clock = data clock / 2.  That assumption
      // does not hold for any device here -- LPDDR5-AiM runs 6400 MT/s at 1250 ps
      // (WCK:CK = 4:1), where the fallback would produce 312 ps.  Read it here,
      // before it is used to convert every nanosecond timing.  The fallback is left
      // in place for a device whose command clock really is half its data clock.
      if (auto provided_tCK = param_group("timing").param<int>("tCK_ps").optional()) {
        m_timing_vals("tCK_ps") = *provided_tCK;
      } else {
        m_timing_vals("tCK_ps") = 1E6 / (m_timing_vals("rate") / 2);
      }
      int tCK_ps = m_timing_vals("tCK_ps");

      // the density-keyed refresh table is gone, and with it the dq_id and
      // rate_id lambdas that indexed the preset tables and were already computed
      // without being read.  tRFCab, tRFCpb, tPBR2PBR, tPBR2ACT and tREFI are now
      // written in the configuration file like every other timing.  The decision leaves
      // density as an organization sanity check only.

      // Overwrite timing parameters with any user-provided value
      // Rate and tCK should not be overwritten
      for (int i = 1; i < m_timings.size() - 1; i++) {
        auto timing_name = std::string(m_timings(i));

        if (auto provided_timing = param_group("timing").param<int>(timing_name).optional()) {
          // Check if the user specifies in the number of cycles (e.g., nRCD)
          m_timing_vals(i) = *provided_timing;
        } else if (auto provided_timing = param_group("timing").param<float>(timing_name.replace(0, 1, "t")).optional()) {
          // Check if the user specifies in nanoseconds (e.g., tRCD)
          m_timing_vals(i) = JEDEC_rounding(*provided_timing, tCK_ps);
        }
      }

      // Check if there is any uninitialized timings
      for (int i = 0; i < m_timing_vals.size(); i++) {
        if (m_timing_vals(i) == -1) {
          throw ConfigurationError("In \"{}\", timing {} is not specified!", get_name(), m_timings(i));
        }
      }
      // nCLREG / nCLGB / nCWLREG / nCWLGB / nWPRE used to be assigned here as
      // literals, after the override loop above, so a value written in the
      // configuration file never reached m_command_latencies below.  They now come
      // from the configuration like every other timing.  The literals matched the
      // values LPDDR5-AiM had carried (0 / 1 / 1 / 1 / 1), so this device's numbers
      // do not move; the assignment already sits ahead of the reads below.

      /********************************************************************************
       * Set execution time (completion latency) for the commands for pending
       *********************************************************************************/
      // Conventional RD/WR commands
      m_command_latencies("RD16") = m_timing_vals("nCL") + m_timing_vals("nBL16");
      m_command_latencies("WR16") = m_timing_vals("nCWL") + m_timing_vals("nBL16");
      // AiM compute commands.  Kept at 1 -- no sourced
      // value exists for the compute latency (ISSCC / HotChips / CENT all use 1).
      // Revisit in the number-format work, where per-format relative latency gives
      // a basis.
      /* How many times the compute unit has to go round for one
       * column access.  The unit has one multiplier per element of a column access at
       * the device's own element width, which is 16 for the BF16 unit the AiM paper
       * describes.  A narrower element puts more elements in the same column access,
       * and with the multiplier count kept at 16 the command goes round more than
       * once.  The decision is to multiply the command's completion latency by that
       * count: the accumulator's time budget is already at
       * its limit in the paper, so widening the unit instead is not free.
       *
       * The three AiM device files state lanes outright, so the figure the format
       * comparison rests on is readable in the file that sets the element width.  The
       * default is kept for a device file with no format block at all: it is the
       * element count at 16-bit elements, which leaves such a device unchanged. */
      int fmt_element_bits = param_group("format")
                                 .param<int>("element_bits").default_val(16);
      int lanes = param_group("format").param<int>("lanes").default_val(
          m_internal_prefetch_size * m_organization.dq / 8 * 8 / 16);
      int elems_per_access =
          m_internal_prefetch_size * m_organization.dq / 8 * 8 / fmt_element_bits;
      int passes = (lanes > 0 && elems_per_access > lanes)
                       ? (elems_per_access + lanes - 1) / lanes : 1;
      m_mac_passes = passes;

      /* Applying a block scale is a shift into the accumulator, so
       * it costs one stage at the accumulator's input.  No public source gives its
       * length, so it is a device file entry that defaults to nothing: a device whose
       * format has no block scale is unchanged, and a device with one can be given a
       * figure when a source for it exists.  It is added to the compute commands
       * because that is where the shift sits. */
      int scale_bits = param_group("format").param<int>("scale_bits").default_val(0);
      int scale_apply = scale_bits
                            ? param_group("format")
                                  .param<int>("scale_apply_cycles").default_val(0)
                            : 0;
      passes += scale_apply;

      // Reusing the MAC lanes occupies one column-command slot per pass. The
      // final pass completes one cycle after it starts; the next MAC can start
      // only after its full nCCDL slot. A one-pass format keeps its old latency.
      int mac_latency = 1 + (m_mac_passes - 1) * m_timing_vals("nCCDL") + scale_apply;
      m_command_latencies("MACSB") = mac_latency;
      m_command_latencies("AFSB")  = passes;
      m_command_latencies("RDCP")  = 1;
      m_command_latencies("WRCP")  = 1;
      m_command_latencies("MAC4B_INTRA") = mac_latency;
      m_command_latencies("AF4B_INTRA")  = passes;
      m_command_latencies("MACAB") = mac_latency;
      m_command_latencies("AFAB")  = passes;
      m_command_latencies("EWMUL") = passes;
      m_command_latencies("EWADD") = passes;
      m_command_latencies("WRBK")  = 1;
      m_command_latencies("WRGB")  = m_timing_vals("nCWLGB")  + m_timing_vals("nBL16");
      m_command_latencies("WRMAC") = m_timing_vals("nCWLREG") + m_timing_vals("nBL16");
      m_command_latencies("WRBIAS") = m_timing_vals("nCWLREG") + m_timing_vals("nBL16");
      m_command_latencies("RDMAC") = m_timing_vals("nCLREG")  + m_timing_vals("nBL16");
      m_command_latencies("RDAF")  = m_timing_vals("nCLREG")  + m_timing_vals("nBL16");

      // Populate the timing constraints
      #define V(timing) (m_timing_vals(timing))
      populate_timingcons(this, {
        /***************************************************************************************************
         *                                            Channel
         ***************************************************************************************************/
        /************************************************************
         * CAS <-> CAS
         * Data bus (DQ) occupancy.  SA-7 residual: only commands that drive the
         * external DQ pins belong here.  Matches CENT GDDR6.cpp:781-782
         * (RD / RDA / RDMAC16 / RDAF16 and WR / WRA / WRGB / WRMAC16); WRBIAS is
         * this fork's split of WRMAC.  Compute / copy commands (MAC*, AF*, EW*,
         * RDCP, WRCP, WRBK, WRAFLUT) keep data inside the chip -- the same set
         * SA-7 removed from the WCK2CK sync.
         *************************************************************/
        {.level = "channel", .preceding = {"RD16", "RD16A", "RDMAC", "RDAF"}, .following = {"RD16", "RD16A", "RDMAC", "RDAF"}, .latency = V("nBL16")},
        {.level = "channel", .preceding = {"WR16", "WR16A", "WRGB", "WRMAC", "WRBIAS"}, .following = {"WR16", "WR16A", "WRGB", "WRMAC", "WRBIAS"}, .latency = V("nBL16")},
        /***************************************************************************************************
         *                                     DIFFERENT BankGroup (Rank)
         ***************************************************************************************************/
        /************************************************************
         * RAS <-> RAS
         *************************************************************/
        // ACT <-> ACT
        {.level = "rank", .preceding = {"ACT16-1"}, .following = {"ACT16-1"}, .latency = V("nRRDS")},
        {.level = "rank", .preceding = {"ACT4_BG-1"}, .following = {"ACT-1", "ACT4_BG-1"}, .latency = V("nRRDS")},
        {.level = "rank", .preceding = {"ACT-1"}, .following = {"ACT-1", "ACT4_BG-1"}, .latency = V("nRRDS")},
        {.level = "rank", .preceding = {"ACT-1"}, .following = {"ACT-1"}, .latency = V("nFAW"), .window = 4},
        // ACT <-> PRE
        {.level = "rank", .preceding = {"ACT-1", "ACT4_BG-1", "ACT16-1"}, .following = {"PREA"}, .latency = V("nRAS")},
        {.level = "rank", .preceding = {"PREA"},  .following = {"ACT-1", "ACT4_BG-1", "ACT16-1"}, .latency = V("nRPab")},
        {.level = "rank", .preceding = {"PRE4_BG"}, .following = {"ACT16-1"}, .latency = V("nRPab")},
        {.level = "rank", .preceding = {"PRE"}, .following = {"ACT16-1"}, .latency = V("nRPpb")},
        // Auto-precharge then all-bank activate. Absent from LPDDR5-AiM.
        {.level = "rank", .preceding = {"RD16A"}, .following = {"ACT16-1"}, .latency = V("nRTPS")+V("nRPpb")},
        {.level = "rank", .preceding = {"WR16A"}, .following = {"ACT16-1"}, .latency = V("nCWL")+V("nBL16")+V("nWR")+V("nRPpb")},
        /************************************************************
         * CAS <-> RAS
         *************************************************************/
        // An AiM compute command cannot be issued at nRCD after the ACT -
        // it also needs its own compute overhead. nRCDRD* is the
        // ACT->issue interval and already contains nRCD, so it replaces nRCD here.
        // WRAFLUT/WRBK move data only and keep nRCD.
        {.level = "rank", .preceding = {"ACT-1", "ACT4_BG-1", "ACT16-1"}, .following = {"MACAB"}, .latency = V("nRCDRDMAC")},
        {.level = "rank", .preceding = {"ACT-1", "ACT4_BG-1", "ACT16-1"}, .following = {"AFAB"}, .latency = V("nRCDRDAF")},
        {.level = "rank", .preceding = {"ACT-1", "ACT4_BG-1", "ACT16-1"}, .following = {"WRAFLUT", "WRBK"}, .latency = V("nRCDWR")},
        {.level = "rank", .preceding = {"RD16", "RD16A", "MAC4B_INTRA", "AF4B_INTRA", "EWMUL", "EWADD", "MACAB", "AFAB", "MACSB", "AFSB", "RDCP"}, .following = {"PREA"}, .latency = V("nRTPS")},
        {.level = "rank", .preceding = {"WR16", "WR16A", "WRAFLUT", "WRBK", "WRCP"}, .following = {"PREA"}, .latency = V("nCWL")+V("nBL16")+V("nWR")},
        /************************************************************
         * CAS <-> CAS
         *************************************************************/
        // RD -> RD, WR -> WR
        {.level = "rank", .preceding = {"RD16", "RD16A", "MAC4B_INTRA", "AF4B_INTRA", "EWMUL", "EWADD", "MACAB", "AFAB", "MACSB", "AFSB", "RDCP"}, .following = {"RD16", "RD16A", "MAC4B_INTRA", "AF4B_INTRA", "EWMUL", "EWADD", "MACAB", "AFAB", "MACSB", "AFSB", "RDCP"}, .latency = V("nCCDS")},
        // Consecutive all-bank compute commands are spaced by nCCDL, not
        // nCCDS.  JESD238B.01 Table 93 applies tCCD_L "when seamless consecutive Write
        // or Read commands access to the banks in the same bank group" (NOTE 14) and
        // tCCD_S to different bank groups (NOTE 15).  An all-bank command acts on every
        // bank group of the rank, so two consecutive ones are a same-bank-group access
        // by construction and tCCD_S can never be the applicable case.  Samsung HBM-PIM
        // (ISCA'21) states the same for all-bank PIM mode on vendor silicon, and
        // AttAcc's power-unconstrained preset spaces consecutive MAC_AB by tCCD_L.
        //
        // The rule sits at rank level because that is these commands' action scope.  It
        // does not belong in the bankgroup-level nCCDL rule below: their address is
        // decoded to column level while they act on the whole rank, so a bankgroup-level
        // rule would constrain only the one bank group named in the address instead of
        // all of them.
        //
        // LPDDR5-AiM and GDDR6-AiM have tCCD_S == tCCD_L, so this rule is redundant
        // there and their numbers do not move -- verified by the regression test.
        {.level = "rank", .preceding = {"MACAB", "AFAB"}, .following = {"MACAB", "AFAB"}, .latency = V("nCCDL")},
        {.level = "rank", .preceding = {"WR16", "WR16A", "WRAFLUT", "WRBK", "WRCP"}, .following = {"WR16", "WR16A", "WRAFLUT", "WRBK", "WRCP"}, .latency = V("nCCDS")},
        // RD -> WR; Minimum Read to Write.  The old constant +2 folded in the
        // 1-cycle WCK preamble ("Assuming tWPRE = 1 tCK").  Split it into a +1 bus
        // turnaround plus nWPRE, matching AiM_GDDR6.cpp.  nWPRE = 1, so the sum is 2
        // as before.
        {.level = "rank", .preceding = {"RD16", "RD16A", "MAC4B_INTRA", "AF4B_INTRA", "EWMUL", "EWADD", "MACAB", "AFAB", "MACSB", "AFSB", "RDCP"}, .following = {"WR16", "WR16A", "WRAFLUT", "WRBK", "WRCP"}, .latency = V("nCL")+V("nBL16")+V("nBTA")-V("nCWL")+V("nWPRE")},
        // WR -> RD; Minimum Read after Write
        {.level = "rank", .preceding = {"WR16", "WR16A", "WRAFLUT", "WRBK", "WRCP"}, .following = {"RD16", "RD16A", "MAC4B_INTRA", "AF4B_INTRA", "EWMUL", "EWADD", "MACAB", "AFAB", "MACSB", "AFSB", "RDCP"}, .latency = V("nCWL")+V("nBL16")+V("nWTRS")},
        /************************************************************
         * CAS <-> CAS between sibling ranks.  These three moved to the
         * rank_shares_dq block after this call -- they only hold where two ranks
         * share the DQ pins.
         *************************************************************/
        /************************************************************
         * REF
         *************************************************************/
        /// RAS <-> REF
        {.level = "rank", .preceding = {"ACT-1", "ACT4_BG-1", "ACT4_BG-2", "ACT16-1", "ACT16-2"}, .following = {"REFab"}, .latency = V("nRC")},
        {.level = "rank", .preceding = {"PRE", "PRE4_BG"},   .following = {"REFab"}, .latency = V("nRPpb")},
        {.level = "rank", .preceding = {"PREA"},  .following = {"REFab"}, .latency = V("nRPab")},
        {.level = "rank", .preceding = {"RD16A"}, .following = {"REFab"}, .latency = V("nRPpb")+V("nRTPS")},
        {.level = "rank", .preceding = {"WR16A"}, .following = {"REFab"}, .latency = V("nCWL")+V("nBL16")+V("nWR")+V("nRPpb")},
        {.level = "rank", .preceding = {"REFab"}, .following = {"REFab", "ACT-1", "ACT4_BG-1", "ACT4_BG-2", "ACT16-1", "ACT16-2", "PRE", "PRE4_BG", "PREA", "REFpb"}, .latency = V("nRFCab")},
        {.level = "rank", .preceding = {"ACT-1"}, .following = {"REFpb"}, .latency = V("nPBR2ACT")},
        {.level = "rank", .preceding = {"REFpb"}, .following = {"REFpb"}, .latency = V("nPBR2PBR")},
        // the rest of GDDR6-AiM's per-bank refresh model.  The current setting
        // issues all-bank refresh only (RefreshManager: AllBank), so REFpb is never
        // issued and none of these bind on the reference kernels; they make nRFCpb --
        // declared and filled but referenced nowhere until now -- actually used.
        {.level = "rank", .preceding = {"PRE"}, .following = {"REFpb"}, .latency = V("nRPpb")},
        {.level = "rank", .preceding = {"RD16A"}, .following = {"REFpb"}, .latency = V("nRPpb")+V("nRTPS")},
        {.level = "rank", .preceding = {"WR16A"}, .following = {"REFpb"}, .latency = V("nCWL")+V("nBL16")+V("nWR")+V("nRPpb")},
        // nRREFD is 0 on this device: LPDDR5-AiM carries no REFpb -> ACT
        // constraint of its own, so a zero latency reproduces its behaviour exactly.
        {.level = "rank", .preceding = {"REFpb"}, .following = {"ACT-1"}, .latency = V("nRREFD")},
        // Two-bank refresh.  REFp2b is GDDR6-AiM's command; LPDDR5-AiM
        // and HBM3-AiM do not carry it.  The five pairs go in unconditionally rather
        // than behind a per-device command list: no request type translates to REFp2b
        // and no refresh manager issues it, so a constraint on it can never bind, and
        // the device that does own it keeps its spacing.  GDDR6-AiM's channel level
        // becomes rank here, nRP becomes nRPpb and nRTP becomes nRTPS,
        // matching the REFpb rows above.
        {.level = "rank", .preceding = {"ACT-1"},  .following = {"REFp2b"}, .latency = V("nRRDL")},
        {.level = "rank", .preceding = {"PRE"},    .following = {"REFp2b"}, .latency = V("nRPpb")},
        {.level = "rank", .preceding = {"RD16A"},  .following = {"REFp2b"}, .latency = V("nRPpb")+V("nRTPS")},
        {.level = "rank", .preceding = {"WR16A"},  .following = {"REFp2b"}, .latency = V("nCWL")+V("nBL16")+V("nWR")+V("nRPpb")},
        {.level = "rank", .preceding = {"REFp2b"}, .following = {"ACT-1"},  .latency = V("nRREFD")},
        /***************************************************************************************************
         *                                     SAME BankGroup (Rank)
         ***************************************************************************************************/
        /************************************************************ 
         * RAS <-> RAS
         *************************************************************/
        {.level = "bankgroup", .preceding = {"ACT-1"}, .following = {"ACT-1"}, .latency = V("nRRDL")},
        {.level = "bankgroup", .preceding = {"ACT-1", "ACT4_BG-1", "ACT16-1"}, .following = {"PRE4_BG"}, .latency = V("nRAS")},
        {.level = "bankgroup", .preceding = {"PRE4_BG"}, .following = {"ACT-1", "ACT4_BG-1"}, .latency = V("nRPab")},
        {.level = "bankgroup", .preceding = {"PRE"}, .following = {"ACT4_BG-1"}, .latency = V("nRPpb")},
        // Auto-precharge then 4-bank activate. Absent from LPDDR5-AiM.
        {.level = "bankgroup", .preceding = {"RD16A"}, .following = {"ACT4_BG-1"}, .latency = V("nRTPL")+V("nRPpb")},
        {.level = "bankgroup", .preceding = {"WR16A"}, .following = {"ACT4_BG-1"}, .latency = V("nCWL")+V("nBL16")+V("nWR")+V("nRPpb")},
        /************************************************************
         * CAS <-> RAS
         *************************************************************/
        // Same as the rank level above. Note nRCDEWMUL (10) is *smaller*
        // than nRCD (15): unlike the others it is an absolute SDK figure and does not
        // include nRCD, so EWMUL/EWADD are relaxed rather than tightened here.
        {.level = "bankgroup", .preceding = {"ACT4_BG-1", "ACT16-1"}, .following = {"MAC4B_INTRA"}, .latency = V("nRCDRDMAC")},
        {.level = "bankgroup", .preceding = {"ACT4_BG-1", "ACT16-1"}, .following = {"AF4B_INTRA"}, .latency = V("nRCDRDAF")},
        // #1b: EWADD stays a bankgroup command (comsys-lab design; the reference
        // arkhadem/aim_simulator leaves ISR_EWADD as a GPR op).  The preset has no
        // nRCDEWADD, so EWADD shares nRCDEWMUL with EWMUL -- our extension, not a
        // sourced value.
        {.level = "bankgroup", .preceding = {"ACT4_BG-1", "ACT16-1"}, .following = {"EWMUL", "EWADD"}, .latency = V("nRCDEWMUL")},
        {.level = "bankgroup", .preceding = {"RD16", "RD16A", "MAC4B_INTRA", "AF4B_INTRA", "EWMUL", "EWADD", "MACAB", "AFAB", "MACSB", "AFSB", "RDCP"}, .following = {"PRE4_BG"}, .latency = V("nRTPL")},
        // WR16 added -- LPDDR5-AiM closed a bankgroup after WRCP/WRAFLUT/WRBK
        // but not after a plain WR16.  This is the one added pair 05_InstCheck can reach.
        {.level = "bankgroup", .preceding = {"WR16", "WRAFLUT", "WRBK", "WRCP"}, .following = {"PRE4_BG"}, .latency = V("nCWL")+V("nBL16")+V("nWR")},
        /************************************************************
         * CAS <-> CAS
         *************************************************************/
        {.level = "bankgroup", .preceding = {"RD16", "RD16A", "MACSB", "AFSB", "RDCP"}, .following = {"RD16", "RD16A", "MACSB", "AFSB", "RDCP"}, .latency = V("nCCDL")},
        {.level = "bankgroup", .preceding = {"WR16", "WR16A", "WRCP"}, .following = {"WR16", "WR16A", "WRCP"}, .latency = V("nCCDL")},
        {.level = "bankgroup", .preceding = {"WR16", "WR16A", "WRCP"}, .following = {"RD16", "RD16A", "MAC4B_INTRA", "AF4B_INTRA", "EWMUL", "EWADD", "MACSB", "AFSB", "RDCP"}, .latency = V("nCWL")+V("nBL16")+V("nWTRL")},
        /***************************************************************************************************
         *                                             Bank
         ***************************************************************************************************/
        /************************************************************
         * RAS <-> RAS
         *************************************************************/
        {.level = "bank", .preceding = {"ACT-1"}, .following = {"ACT-1"}, .latency = V("nRC")},
        {.level = "bank", .preceding = {"ACT-1", "ACT4_BG-1", "ACT16-1"}, .following = {"PRE"}, .latency = V("nRAS")},
        {.level = "bank", .preceding = {"PRE"},   .following = {"ACT-1"}, .latency = V("nRPpb")},
        /************************************************************
         * CAS <-> RAS
         *************************************************************/
        // Single-bank AiM commands need nRCD plus their own compute overhead,
        // i.e. nRCDRD* / nRCDWRCP (those are ACT->issue intervals and
        // already include nRCD). Plain RD16/WR16 keep nRCD.
        {.level = "bank", .preceding = {"ACT-1", "ACT4_BG-1", "ACT16-1"}, .following = {"RD16", "RD16A"}, .latency = V("nRCDRD")},
        {.level = "bank", .preceding = {"ACT-1", "ACT4_BG-1", "ACT16-1"}, .following = {"WR16", "WR16A"}, .latency = V("nRCDWR")},
        {.level = "bank", .preceding = {"ACT-1", "ACT4_BG-1", "ACT16-1"}, .following = {"MACSB"}, .latency = V("nRCDRDMAC")},
        {.level = "bank", .preceding = {"ACT-1", "ACT4_BG-1", "ACT16-1"}, .following = {"AFSB"}, .latency = V("nRCDRDAF")},
        {.level = "bank", .preceding = {"ACT-1", "ACT4_BG-1", "ACT16-1"}, .following = {"RDCP"}, .latency = V("nRCDRDCP")},
        {.level = "bank", .preceding = {"ACT-1", "ACT4_BG-1", "ACT16-1"}, .following = {"WRCP"}, .latency = V("nRCDWRCP")},
        {.level = "bank", .preceding = {"RD16", "MAC4B_INTRA", "AF4B_INTRA", "EWMUL", "EWADD", "MACAB", "AFAB", "MACSB", "AFSB", "RDCP"}, .following = {"PRE"}, .latency = V("nRTPL")},
        {.level = "bank", .preceding = {"WR16", "WRAFLUT", "WRBK", "WRCP"},  .following = {"PRE"}, .latency = V("nCWL")+V("nBL16")+V("nWR")},
        {.level = "bank", .preceding = {"RD16A"}, .following = {"ACT-1"}, .latency = V("nRTPL")+V("nRPpb")},
        {.level = "bank", .preceding = {"WR16A"}, .following = {"ACT-1"}, .latency = V("nCWL")+V("nBL16")+V("nWR")+V("nRPpb")},
        /************************************************************
         * RAS <-> REFpb  (bank level)
         * The bank must be precharged before REFpb, and reopened only after nRFCpb.
         * GDDR6-AiM has a single nRP, split here the way LPDDR5-AiM
         * splits it -- per-bank PRE takes nRPpb, 4-bank and all-bank PRE take nRPab.
         *************************************************************/
        {.level = "bank", .preceding = {"ACT-1", "ACT4_BG-1", "ACT16-1"}, .following = {"REFpb"}, .latency = V("nRC")},
        {.level = "bank", .preceding = {"PRE"}, .following = {"REFpb"}, .latency = V("nRPpb")},
        {.level = "bank", .preceding = {"PRE4_BG", "PREA"}, .following = {"REFpb"}, .latency = V("nRPab")},
        {.level = "bank", .preceding = {"RD16A"}, .following = {"REFpb"}, .latency = V("nRPpb")+V("nRTPL")},
        {.level = "bank", .preceding = {"WR16A"}, .following = {"REFpb"}, .latency = V("nCWL")+V("nBL16")+V("nWR")+V("nRPpb")},
        {.level = "bank", .preceding = {"REFpb"}, .following = {"ACT-1", "ACT4_BG-1", "ACT16-1"}, .latency = V("nRFCpb")},
        });

      /* CAS <-> CAS between sibling ranks, where nCS (rank switching) is
       * needed for a new DQS.  These three model one DQ bus shared by the ranks: a
       * burst holds the pins for nBL16, switching rank costs nCS, and a read after a
       * write waits out nCL - nCWL so the two data phases do not collide.  A device
       * whose ranks have separate pins -- HBM3-AiM, where the rank level carries a
       * pseudo channel and JESD238B.01 3.1.2 gives each its own DWORD -- does not
       * register them.  populate_timingcons appends (dram/spec.h:86), so calling it
       * again keeps everything above. */
      if (m_rank_shares_dq) {
        populate_timingcons(this, {
        // RD -> RD/WR
        {.level = "rank", .preceding = {"RD16", "RD16A", "MAC4B_INTRA", "AF4B_INTRA", "EWMUL", "EWADD", "MACAB", "AFAB", "MACSB", "AFSB", "RDCP"}, .following = {"RD16", "RD16A", "MAC4B_INTRA", "AF4B_INTRA", "EWMUL", "EWADD", "MACAB", "AFAB", "WR16", "WR16A", "WRAFLUT", "WRBK", "MACSB", "AFSB", "RDCP", "WRCP"}, .latency = V("nBL16")+V("nCS"), .is_sibling = true},
        // WR -> RD
        {.level = "rank", .preceding = {"WR16", "WR16A", "WRAFLUT", "WRBK", "WRCP"}, .following = {"RD16", "RD16A", "MAC4B_INTRA", "AF4B_INTRA", "EWMUL", "EWADD", "MACAB", "AFAB", "MACSB", "AFSB", "RDCP"}, .latency = V("nCL")+V("nBL16")+V("nCS")-V("nCWL"), .is_sibling = true},
        // WR -> WR
        {.level = "rank", .preceding = {"WR16", "WR16A", "WRAFLUT", "WRBK", "WRCP"}, .following = {"WR16", "WR16A", "WRAFLUT", "WRBK", "WRCP"}, .latency = V("nBL16")+V("nCS"), .is_sibling = true},
        });
      }
      if (m_timing_vals("nMODCH") > 0) {
        populate_timingcons(this, {
          {.level = "channel", .preceding = {"TMOD"}, .following = {"ACT-1", "ACT-2", "PRE", "PREA", "RD16", "WR16", "RD16A", "WR16A", "REFab", "REFpb", "MACSB", "AFSB", "RDCP", "WRCP", "ACT4_BG-1", "ACT4_BG-2", "PRE4_BG", "MAC4B_INTRA", "AF4B_INTRA", "EWMUL", "EWADD", "MACAB", "AFAB", "WRAFLUT", "WRBK", "WRGB", "WRMAC", "WRBIAS", "RDMAC", "RDAF"}, .latency = V("nMODCH")},
          {.level = "rank", .preceding = {"EWMUL", "EWADD"}, .following = {"PREA"}, .latency = V("nCWL")+V("nWR")},
          {.level = "bankgroup", .preceding = {"EWMUL", "EWADD"}, .following = {"PRE4_BG"}, .latency = V("nCWL")+V("nWR")},
          {.level = "bank", .preceding = {"EWMUL", "EWADD"}, .following = {"PRE"}, .latency = V("nCWL")+V("nWR")},
          {.level = "channel", .preceding = {"RD16", "RD16A", "MACSB", "RDCP", "RDMAC", "RDAF", "MACAB", "EWMUL"}, .following = {"RDMAC", "RDAF", "MACAB", "EWMUL"}, .latency = V("nCCDL")},
          {.level = "channel", .preceding = {"RDMAC", "RDAF", "MACAB", "EWMUL"}, .following = {"RD16", "RD16A", "MACSB", "RDCP", "RDMAC", "RDAF", "MACAB", "EWMUL"}, .latency = V("nCCDL")},
        });
      }
      #undef V
    };

    void set_actions() {
      m_actions.resize(m_levels.size(), std::vector<ActionFunc_t<Node>>(m_commands.size()));

      #define ACTION_DEF(OP)                                                                                              \
      m_actions[m_levels["rank"]][m_commands[#OP]] = [this] (Node *node, int cmd, const AddrHierarchy_t& addr_h, Clk_t clk) { \
        node->m_final_synced_cycle = clk + m_command_latencies(#OP);                                                      \
      };
      
      // m_final_synced_cycle is exactly the execution time for the command.
      // Rank Actions
      m_actions[m_levels["rank"]][m_commands["PREA"]] = Lambdas::Action::Rank::PREab<AiM_Unified>;
      m_actions[m_levels["rank"]][m_commands["REFab"]] = Lambdas::Action::Rank::REFab<AiM_Unified>;
      m_actions[m_levels["rank"]][m_commands["REFab_end"]] = Lambdas::Action::Rank::REFab_end<AiM_Unified>;
      // m_timings is the compile-time *name* list: m_timings["nCL"] yields the
      // index of "nCL", not its value. The actual value lives in m_timing_vals.
      m_actions[m_levels["rank"]][m_commands["CASRD"]] = [this] (Node* node, int cmd, const AddrHierarchy_t& addr_h, Clk_t clk) {
        node->m_final_synced_cycle = clk + m_timing_vals("nCL") + m_timing_vals("nBL16") + 1;
      };
      m_actions[m_levels["rank"]][m_commands["CASWR"]] = [this] (Node* node, int cmd, const AddrHierarchy_t& addr_h, Clk_t clk) {
        node->m_final_synced_cycle = clk + m_timing_vals("nCWL") + m_timing_vals("nBL16") + 1;
      };
      ACTION_DEF(RD16);
      ACTION_DEF(WR16);
      ACTION_DEF(MACSB);
      ACTION_DEF(AFSB);
      ACTION_DEF(RDCP);
      ACTION_DEF(WRCP);

      // Rank actions; AiM
      m_actions[m_levels["rank"]][m_commands["ACT16-1"]] = [this] (Node* node, int cmd, const AddrHierarchy_t &addr_h, Clk_t clk) {
        for (auto bg : node->m_child_nodes) {
          for (auto bank : bg->m_child_nodes) {
            bank->m_state = m_open_state;
            bank->m_row_state[addr_h[m_levels["row"]]] = m_open_state;
          }
        }
      };
      m_actions[m_levels["rank"]][m_commands["ACT16-2"]]   = Lambdas::Action::Rank::ACTab<AiM_Unified>;
      ACTION_DEF(MACAB);
      ACTION_DEF(AFAB);
      ACTION_DEF(WRAFLUT);
      ACTION_DEF(WRBK);

      ACTION_DEF(MAC4B_INTRA);
      ACTION_DEF(AF4B_INTRA);
      ACTION_DEF(EWMUL);
      ACTION_DEF(EWADD);

      // Bank group Actions; AiM
      // Action for ACT_BG-1: Transition all banks in the group to "Pre-Opened".
      m_actions[m_levels["bankgroup"]][m_commands["ACT4_BG-1"]] = [this] (Node* node, int cmd, const AddrHierarchy_t& addr_h, Clk_t clk) {
        int row_id = addr_h[m_levels["row"]];
        for (auto bank : node->m_child_nodes) {
          bank->m_state = m_open_state;
          bank->m_row_state[row_id] = m_open_state;
        }
      };
      
      // Action for ACT_BG-2: Transition all banks in the group to "Opened".
      m_actions[m_levels["bankgroup"]][m_commands["ACT4_BG-2"]]   = Lambdas::Action::BankGroup::ACT4b_bg<AiM_Unified>;
      m_actions[m_levels["bankgroup"]][m_commands["PRE4_BG"]]     = Lambdas::Action::BankGroup::PRE4b_bg<AiM_Unified>;

      // Bank actions
      m_actions[m_levels["bank"]][m_commands["ACT-1"]] = [this] (Node* node, int cmd, const AddrHierarchy_t& addr_h, Clk_t clk) {
        int row_id = addr_h[m_levels["row"]];
        node->m_state = m_open_state;
        node->m_row_state[row_id] = m_open_state;
      };
      m_actions[m_levels["bank"]][m_commands["ACT-2"]] = Lambdas::Action::Bank::ACT<AiM_Unified>;
      m_actions[m_levels["bank"]][m_commands["PRE"]]   = Lambdas::Action::Bank::PRE<AiM_Unified>;
      m_actions[m_levels["bank"]][m_commands["RD16A"]] = Lambdas::Action::Bank::PRE<AiM_Unified>;
      m_actions[m_levels["bank"]][m_commands["WR16A"]] = Lambdas::Action::Bank::PRE<AiM_Unified>;
    };

    void set_preqs() {
      m_preqs.resize(m_levels.size(), std::vector<PreqFunc_t<Node>>(m_commands.size()));

      // Rank Preqs
      m_preqs[m_levels["rank"]][m_commands["REFab"]] = Lambdas::Preq::Rank::RequireAllBanksClosed<AiM_Unified>;
      m_preqs[m_levels["rank"]][m_commands["RFMab"]] = Lambdas::Preq::Rank::RequireAllBanksClosed<AiM_Unified>;

      m_preqs[m_levels["rank"]][m_commands["REFpb"]] = [this] (Node* node, int cmd, const AddrHierarchy_t& addr_h, Clk_t clk) {
        for (auto bg : node->m_child_nodes) {
          for (auto bank : bg->m_child_nodes) {
            int num_banks_per_bg = m_organization.count[m_levels["bank"]];
            int flat_bankid = bank->m_node_id + bg->m_node_id * num_banks_per_bg;
            if (flat_bankid == addr_h[AiM_Unified::m_levels["bank"]] || flat_bankid == addr_h[AiM_Unified::m_levels["bank"]] + 8) {
              switch (node->m_state) {
                case m_states["Pre-Opened"]: return m_commands["PRE"];
                case m_states["Opened"]: return m_commands["PRE"];
              }
            }
          }
        }
        return cmd;
      };
      
      m_preqs[m_levels["rank"]][m_commands["RFMpb"]] = m_preqs[m_levels["rank"]][m_commands["REFpb"]];

      // Rank Preqs; AiM
      m_preqs[m_levels["rank"]][m_commands["MACAB"]]   = Lambdas::Preq::Rank::RequireAllRowsOpen<AiM_Unified>;
      m_preqs[m_levels["rank"]][m_commands["AFAB"]]    = Lambdas::Preq::Rank::RequireAllRowsOpen<AiM_Unified>;
      m_preqs[m_levels["rank"]][m_commands["WRAFLUT"]] = Lambdas::Preq::Rank::RequireAllRowsOpen<AiM_Unified>;
      m_preqs[m_levels["rank"]][m_commands["WRBK"]]    = Lambdas::Preq::Rank::RequireAllRowsOpen<AiM_Unified>;

      // BankGroup Preqs
      auto bankgroup_preqs = [this] (Node* node, int cmd, const AddrHierarchy_t& addr_h, Clk_t clk) -> int {
        int num_banks_in_bg = 0;
        int num_closed_banks = 0;
        int num_preopen_banks = 0;
        int num_open_banks = 0;

        for (auto bank : node->m_child_nodes) {
          num_banks_in_bg++;
          switch (bank->m_state) {
            case m_states["Opened"]:
              if (bank->m_row_state.find(addr_h[AiM_Unified::m_levels["row"]]) != bank->m_row_state.end()) {
                num_open_banks++;
              } else {
                // CONFLICT; Wrong wro is fully open.
                return m_commands["PRE4_BG"];
              }
              break;
            case m_states["Pre-Opened"]:
              if (bank->m_row_state.find(addr_h[AiM_Unified::m_levels["row"]]) != bank->m_row_state.end()) {
                num_preopen_banks++;
              } else {
                // CONFLICT; Wrong row is pre-open.
                return m_commands["PRE4_BG"];
              }
              break;
            case m_states["Closed"]:
              num_closed_banks++;
              break;
            case m_states["Refreshing"]:
              // the activate, not cmd. REFab -> ACT4_BG-1 carries nRFCab, so
              // returning the activate is what makes the request wait. Returning cmd
              // issued the compute command on a bank whose array is refreshing.
              return m_commands["ACT4_BG-1"];
            default: return m_commands["PRE4_BG"];
          }
        }

        if (num_banks_in_bg == 0) { return cmd; }

        // SA-7: no WCK2CK sync here. This lambda serves MAC4B_INTRA, AF4B_INTRA,
        // EWMUL and EWADD, which read or write bank rows internally and never drive DQ.
        if (num_open_banks == num_banks_in_bg) { return cmd; }
        else if (num_preopen_banks == num_banks_in_bg) { return m_commands["ACT4_BG-2"]; }
        else if (num_closed_banks == num_banks_in_bg) { return m_commands["ACT4_BG-1"]; }
        // Mixed state
        else { return m_commands["PRE4_BG"]; }
      };
      m_preqs[m_levels["bankgroup"]][m_commands["MAC4B_INTRA"]] = bankgroup_preqs;
      m_preqs[m_levels["bankgroup"]][m_commands["AF4B_INTRA"]]  = bankgroup_preqs;
      m_preqs[m_levels["bankgroup"]][m_commands["EWMUL"]]       = bankgroup_preqs;
      m_preqs[m_levels["bankgroup"]][m_commands["EWADD"]]       = bankgroup_preqs;

      // Bank Preqs
      auto bank_preqs = [this] (Node* node, int cmd, const AddrHierarchy_t& addr_h, Clk_t clk) -> int {
        switch (node->m_state) {
          case m_states["Closed"]: return m_commands["ACT-1"];
          case m_states["Pre-Opened"]: return m_commands["ACT-2"];
          case m_states["Opened"]: {
            if (node->m_row_state.find(addr_h[m_levels["row"]]) != node->m_row_state.end()) {
              // SA-7: only RD16 and WR16 move data over DQ and therefore need the
              // WCK2CK sync. MACSB, AFSB, RDCP and WRCP also reach this lambda, but
              // they keep the data inside the chip and never drive the DQ pins.
              if (m_cas_sync &&
                  (cmd == m_commands["RD16"] || cmd == m_commands["WR16"])) {
                Node* rank = node->m_parent_node->m_parent_node;
                if (rank->m_final_synced_cycle < clk) {
                  if (cmd == m_commands["WR16"]) { return m_commands["CASWR"]; }
                  else { return m_commands["CASRD"]; }
                }
              }
              return cmd;
            } else { return m_commands["PRE"]; }
          }
          case m_states["Refreshing"]:
            // the activate, not cmd. REFab -> ACT-1 carries nRFCab, so returning
            // the activate is what makes the request wait. This path is how a plain read
            // and the single-bank AiM commands reached a refreshing bank.
            return m_commands["ACT-1"];
          default: {
            spdlog::error("[Preq::Bank] Invalid bank state for an RD/WR command!");
            std::exit(-1);
          } 
        }
      };
      m_preqs[m_levels["bank"]][m_commands["RD16"]] = bank_preqs;
      m_preqs[m_levels["bank"]][m_commands["WR16"]] = bank_preqs;
      
      // Bank Preqs; AiM
      m_preqs[m_levels["bank"]][m_commands["MACSB"]] = bank_preqs;
      m_preqs[m_levels["bank"]][m_commands["AFSB"]]  = bank_preqs;
      m_preqs[m_levels["bank"]][m_commands["RDCP"]]  = bank_preqs;
      m_preqs[m_levels["bank"]][m_commands["WRCP"]]  = bank_preqs;

      // Rank Preqs; AiM DMA commands (SA-7)
      // WR_GB, WR_MAC, WR_BIAS, RD_MAC and RD_AF exchange data with the host over the
      // DQ pins, so they are the AiM commands that need the WCK2CK sync. They address
      // the rank-wide registers and the global buffer, never a bank row, so there is no
      // row state to inspect here. The sync state itself lives on the rank node, which
      // is also where m_command_action_scope places these commands.
      auto dma_preqs = [this] (Node* node, int cmd, const AddrHierarchy_t& addr_h, Clk_t clk) -> int {
        if (m_cas_sync && node->m_final_synced_cycle < clk) {
          if (cmd == m_commands["WRGB"] || cmd == m_commands["WRMAC"] || cmd == m_commands["WRBIAS"]) {
            return m_commands["CASWR"];
          }
          return m_commands["CASRD"];
        }
        return cmd;
      };
      m_preqs[m_levels["rank"]][m_commands["WRGB"]]   = dma_preqs;
      m_preqs[m_levels["rank"]][m_commands["WRMAC"]]  = dma_preqs;
      m_preqs[m_levels["rank"]][m_commands["WRBIAS"]] = dma_preqs;
      m_preqs[m_levels["rank"]][m_commands["RDMAC"]]  = dma_preqs;
      m_preqs[m_levels["rank"]][m_commands["RDAF"]]   = dma_preqs;
    };

    void set_rowhits() {
      m_rowhits.resize(m_levels.size(), std::vector<RowhitFunc_t<Node>>(m_commands.size()));

      m_rowhits[m_levels["bank"]][m_commands["RD16"]] = Lambdas::RowHit::Bank::RDWR<AiM_Unified>;
      m_rowhits[m_levels["bank"]][m_commands["WR16"]] = Lambdas::RowHit::Bank::RDWR<AiM_Unified>;

      // AiM all-bank
      m_rowhits[m_levels["channel"]][m_commands["MACAB"]]   = Lambdas::RowHit::Channel::RDWR16<AiM_Unified>;
      m_rowhits[m_levels["channel"]][m_commands["AFAB"]]    = Lambdas::RowHit::Channel::RDWR16<AiM_Unified>;
      m_rowhits[m_levels["channel"]][m_commands["WRAFLUT"]] = Lambdas::RowHit::Channel::RDWR16<AiM_Unified>;
      m_rowhits[m_levels["channel"]][m_commands["WRBK"]]    = Lambdas::RowHit::Channel::RDWR16<AiM_Unified>;

      // AiM four-bank
      m_rowhits[m_levels["bankgroup"]][m_commands["MAC4B_INTRA"]] = Lambdas::RowHit::BankGroup::RD4<AiM_Unified>;
      m_rowhits[m_levels["bankgroup"]][m_commands["AF4B_INTRA"]]  = Lambdas::RowHit::BankGroup::RD4<AiM_Unified>;
      m_rowhits[m_levels["bankgroup"]][m_commands["EWMUL"]]       = Lambdas::RowHit::BankGroup::RD4<AiM_Unified>;
      m_rowhits[m_levels["bankgroup"]][m_commands["EWADD"]]       = Lambdas::RowHit::BankGroup::RD4<AiM_Unified>;

      // AiM single bank
      m_rowhits[m_levels["bank"]][m_commands["MACSB"]] = Lambdas::RowHit::Bank::RDWR<AiM_Unified>;
      m_rowhits[m_levels["bank"]][m_commands["AFSB"]]  = Lambdas::RowHit::Bank::RDWR<AiM_Unified>;
      m_rowhits[m_levels["bank"]][m_commands["RDCP"]]  = Lambdas::RowHit::Bank::RDWR<AiM_Unified>;
      m_rowhits[m_levels["bank"]][m_commands["WRCP"]]  = Lambdas::RowHit::Bank::RDWR<AiM_Unified>;
    }

    void set_rowopens() {
      m_rowopens.resize(m_levels.size(), std::vector<RowhitFunc_t<Node>>(m_commands.size()));

      // AiM all-bank
      m_rowopens[m_levels["channel"]][m_commands["MACAB"]]   = Lambdas::RowOpen::Channel::RDWR16<AiM_Unified>;
      m_rowopens[m_levels["channel"]][m_commands["AFAB"]]    = Lambdas::RowOpen::Channel::RDWR16<AiM_Unified>;
      m_rowopens[m_levels["channel"]][m_commands["WRAFLUT"]] = Lambdas::RowOpen::Channel::RDWR16<AiM_Unified>;
      m_rowopens[m_levels["channel"]][m_commands["WRBK"]]    = Lambdas::RowOpen::Channel::RDWR16<AiM_Unified>;

      // AiM four-bank
      m_rowopens[m_levels["bankgroup"]][m_commands["MAC4B_INTRA"]] = Lambdas::RowOpen::BankGroup::RD4<AiM_Unified>;
      m_rowopens[m_levels["bankgroup"]][m_commands["AF4B_INTRA"]]  = Lambdas::RowOpen::BankGroup::RD4<AiM_Unified>;
      m_rowopens[m_levels["bankgroup"]][m_commands["EWMUL"]]       = Lambdas::RowOpen::BankGroup::RD4<AiM_Unified>;
      m_rowopens[m_levels["bankgroup"]][m_commands["EWADD"]]       = Lambdas::RowOpen::BankGroup::RD4<AiM_Unified>;

      // AiM single bank
      m_rowopens[m_levels["bank"]][m_commands["MACSB"]] = Lambdas::RowOpen::Bank::RDWR<AiM_Unified>;
      m_rowopens[m_levels["bank"]][m_commands["AFSB"]]  = Lambdas::RowOpen::Bank::RDWR<AiM_Unified>;
      m_rowopens[m_levels["bank"]][m_commands["RDCP"]]  = Lambdas::RowOpen::Bank::RDWR<AiM_Unified>;
      m_rowopens[m_levels["bank"]][m_commands["WRCP"]]  = Lambdas::RowOpen::Bank::RDWR<AiM_Unified>;
    }

    void create_nodes() {
      int num_channels = m_organization.count[m_levels["channel"]];
      m_banks_per_bankgroup = m_organization.count[m_levels["bank"]];
      m_bankgroups_per_rank = m_organization.count[m_levels["bankgroup"]];
      m_rank_level = m_levels["rank"];
      int ranks = get_level_size("rank");   // -1 when the device has no rank level
      if (ranks < 1) { ranks = 1; m_rank_level = -1; }
      int banks_per_channel = ranks * m_bankgroups_per_rank * m_banks_per_bankgroup;
      m_mac_ready_clk.assign(num_channels, std::vector<Clk_t>(banks_per_channel, 0));
      m_all_banks_mask = (banks_per_channel >= 64)
                             ? ~(uint64_t)0
                             : (((uint64_t)1 << banks_per_channel) - 1);
      for (int i = 0; i < num_channels; i++) {
        Node* channel = new Node(this, nullptr, 0, i);
        m_channels.push_back(channel);
        m_open_rows.push_back(0);
      }
    };
};


}        // namespace Ramulator

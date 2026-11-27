#include "memory_system/memory_system.h"
#include "translation/translation.h"
#include "dram_controller/controller.h"
#include "addr_mapper/addr_mapper.h"
#include "dram/AiM_dram.h"

DECLARE_DEBUG_FLAG(AiMSystem)

namespace Ramulator {

ENABLE_DEBUG_FLAG(AiMSystem)

class AiMSystem final : public IMemorySystem, public Implementation {
  RAMULATOR_REGISTER_IMPLEMENTATION(IMemorySystem, AiMSystem, "AiMSystem", "An AiM-based memory system.");

  public:
    void init() override {
      // Create device (a top-level node wrapping all channel nodes)
      m_dram = create_child_ifce<IDRAM>();
      m_addr_mapper = create_child_ifce<IAddrMapper>();
      num_chs = m_dram->get_level_size("channel");
      s_num_reqs = std::vector<std::vector<int64_t>>(num_chs, std::vector<int64_t>(Request::Type::UNKNOWN, 0));
      s_num_rejected_reqs = std::vector<int64_t>(num_chs, 0);

      // Create memory controllers
      for (int i = 0; i < num_chs; i++) {
        IDRAMController* controller = create_child_ifce<IDRAMController>();
        controller->m_impl->set_id(fmt::format("Channel {}", i));
        controller->m_channel_id = i;
        m_controllers.push_back(controller);

        for (int req_type = 0; req_type < Request::Type::UNKNOWN; req_type++) {
          register_stat(s_num_reqs[i][req_type])
            .name(fmt::format("CH{}_num_{}_reqs", i, str_type_name(req_type)));
        }
        register_stat(s_num_rejected_reqs[i])
          .name(fmt::format("CH{}_num_rejected_reqs", i));
      }

      // Register total simulation cycles
      register_stat(s_total_cycles).name("total_simulation_cycles");

      auto existing_logger = Logging::get("AiMSystem");
      if (existing_logger) { m_logger = existing_logger; }
      else { m_logger = Logging::create_logger("AiMSystem"); }
      DEBUG_LOG(AiMSystem, m_logger, "AiM Memory System initialized!");
    };

    bool send(Request req) override {
      if (req.addr_h.empty()) {
        m_addr_mapper->apply(req);
      }
      int ch_id = req.addr_h[0];
      DEBUG_LOG(AiMSystem, m_logger,
                "[AiMulator: MemSystem] channel_id = {}",
                ch_id);
      bool is_success = m_controllers[ch_id]->send(req);
      if (is_success) {
        if (req.type_id >= 0 && req.type_id < Request::Type::UNKNOWN) {
          s_num_reqs[ch_id][req.type_id]++;
        }
      } else {
        s_num_rejected_reqs[ch_id]++;
      }
      DEBUG_LOG(AiMSystem, m_logger,
                "[AiMulator: MemSystem] is send() success? = {}",
                is_success);
      return is_success;
    };

    /* This was declared to return a bool and left with an empty
     * body, so it returned whatever happened to be in the register and the packet
     * trace frontend died on the first command it sent.  The frontend hands over one
     * request per channel the command speaks to, and retries the whole group until it
     * is taken, so the group has to be remembered: sending the accepted ones again on
     * a retry would count them twice.  m_group_sent is how many of the current group
     * have already gone. */
    bool send(std::vector<Request> req_vec) override {
      while (m_group_sent < req_vec.size()) {
        Request req = req_vec[m_group_sent];
        m_addr_mapper->apply(req);
        int ch_id = req.addr_h[0];
        if (!m_controllers[ch_id]->send(req)) {
          s_num_rejected_reqs[ch_id]++;
          return false;
        }
        s_num_reqs[ch_id][req.type_id]++;
        m_group_sent++;
      }
      m_group_sent = 0;
      return true;
    };
    
    void tick() override {
      m_clk++;
      s_total_cycles++;
      m_dram->tick();
      for (auto controller : m_controllers) {
        controller->tick();
      }
    };

    float get_tCK() override {
      return m_dram->m_timing_vals("tCK_ps") / 1000.0f;
    }

    void print_stats(YAML::Emitter& emitter) override {
      std::string req_type_name[] = {
        "Read", "Write", "MAC_SBK", "AF_SBK", "COPY_BKGB", "COPY_GBBK",
        "MAC_4BK_INTRA_BG", "AF_4BK_INTRA_BG", "EWMUL", "EWADD",
        "MAC_ABK", "AF_ABK", "WR_AFLUT", "WR_BK",
        "WR_GB", "WR_MAC", "WR_BIAS", "RD_MAC", "RD_AF"
      };

      const auto& registry = m_stats.registry();

      emitter << YAML::Key << "AiMSystem_Stats";
      emitter << YAML::Value << YAML::BeginMap;

      // Total simulation cycles
      auto cycles_it = registry.find("total_simulation_cycles");
      if (cycles_it != registry.end()) {
        cycles_it->second->emit_to(emitter);
      }

      // Per-channel statistics
      for (int i = 0; i < num_chs; i++) {
        emitter << YAML::Key << fmt::format("Channel_{}", i);
        emitter << YAML::Value << YAML::BeginMap;

        // Request counts by type
        emitter << YAML::Key << "Requests";
        emitter << YAML::Value << YAML::BeginMap;
        for (int j = 0; j < Request::Type::UNKNOWN; j++) {
          std::string name = fmt::format("CH{}_num_{}_reqs", i, req_type_name[j]);
          auto it = registry.find(name);
          if (it != registry.end()) {
            it->second->emit_to(emitter);
          }
        }
        emitter << YAML::EndMap;

        // Rejected requests
        std::string rejected_key = fmt::format("CH{}_num_rejected_reqs", i);
        auto rejected_it = registry.find(rejected_key);
        if (rejected_it != registry.end()) {
          rejected_it->second->emit_to(emitter);
        }

        emitter << YAML::EndMap;
      }

      // Print all my children
      for (auto child_impl : m_children) {
        if (child_impl->has_stats()) {
          emitter << YAML::Newline;
          emitter << YAML::Newline;
        }
        child_impl->print_stats(emitter);
      }

      emitter << YAML::EndMap;
      emitter << YAML::Newline;
    }
    
  protected:
    Clk_t m_clk = 0;
    size_t m_group_sent = 0;   // progress through the current group
    IDRAM* m_dram;
    uint16_t num_chs;
    IAddrMapper* m_addr_mapper;
    std::vector<IDRAMController*> m_controllers;
    Logger_t m_logger;
    std::queue<Request> request_queue;
    std::queue<Request> aim_reqs_waiting_queue;
    std::function<void(Request &)> callback;

    // Statistics
    // int64_t: see the note in AiM_controller.cpp - 32 bits is not enough for
    // a long simulation.
    std::vector<std::vector<int64_t>> s_num_reqs;   // [channel][type] -> count
    std::vector<int64_t> s_num_rejected_reqs;       // [channel] -> rejected count
    int64_t s_total_cycles = 0;
};
}   // namespace Ramulator

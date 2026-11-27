#include <filesystem>
#include <iostream>
#include <fstream>
#include <memory>
#include <queue>

#include "frontend/frontend.h"
#include "base/AiM_request.h"
#include "base/exception.h"
#include "addr_mapper/addr_mapper.h"

namespace Ramulator {

namespace fs = std::filesystem;

class AiMPacketTrace : public IFrontEnd, public Implementation {
  RAMULATOR_REGISTER_IMPLEMENTATION(IFrontEnd, AiMPacketTrace, "AiMPacketTrace", "AiM memory address trace.")

  public:
    IDRAM* m_dram = nullptr;
    std::vector<int> m_addr_bits;
    Addr_t m_tx_offset = -1;

  public:
    void init() override {
      std::string trace_path_str = param<std::string>("path").desc("Path to the read write trace file.").required();
      m_clock_ratio = param<uint>("clock_ratio").required();
      /* How many ticks to wait after a request is taken before
       * offering the next one.  Zero puts the requests back to back, which is the
       * lower bound on time, and raising it spaces them out so that the sensitivity
       * to the gap can be reported alongside. */
      m_gap = param<uint>("gap").default_val(0);
      m_global_sync_wait = param<bool>("global_sync_wait").desc("CENT comparison-only global synchronization wait rule").default_val(false);
      m_cent_exact_match = param<bool>("cent_exact_match").desc("CENT comparison-only exact host/controller match").default_val(false);
      m_addr_mapper = create_child_ifce<IAddrMapper>();
      auto existing_logger = Logging::get("AiMPacketTrace");
      if (existing_logger) { m_logger = existing_logger; }
      else {
        m_logger = Logging::create_logger("AiMPacketTrace");
        m_logger->info("Loading trace file {} ...", trace_path_str);
        init_trace(trace_path_str);
        m_logger->info("Loaded {} lines.", m_trace.size());
      }
    };

    void setup(IFrontEnd* frontend, IMemorySystem* memory_system) override {
      if (m_cent_exact_match) {
        auto dram = memory_system->get_ifce<IDRAM>();
        m_num_channels = dram->get_level_size("channel");
        m_remaining_reqs.resize(m_num_channels);
      }
    };

    // AiMulator trace-based
    void tick() override {
      if (m_cent_exact_match) {
        tick_cent_exact();
        return;
      }
      if (m_curr_trace_idx >= m_trace.size()) return;
      if (m_wait) { m_wait--; return; }
      if (m_global_sync_wait && m_sync_barrier && *m_sync_barrier > 0) return;

      while (m_curr_trace_idx < m_trace.size() && m_trace[m_curr_trace_idx].is_sync) {
        if (m_global_sync_wait && m_done_count < m_trace_count) {
          return;
        }
        m_curr_trace_idx++;
        m_trace_count++;
        m_done_count++;
      }
      if (m_curr_trace_idx >= m_trace.size()) return;

      const Trace& t = m_trace[m_curr_trace_idx];

      bool request_sent = false;

      auto done = [this](Request&) { m_done_count++; };
      if (!t.is_aim) {
        Request rw_req = Request(t.addr, t.type_id);
        rw_req.callback = done;
        request_sent = m_memory_system->send(rw_req);
      } else {
        if (!m_has_pending_aim) {
          m_pending_aim_reqs = convert_aim_pkt_trace_to_aim_reqs(t);
          /* One trace line becomes one request per channel the command speaks to, and
           * the line is done when they all are. */
          auto remaining = std::make_shared<int>((int)m_pending_aim_reqs.size());
          for (auto& r : m_pending_aim_reqs) {
            r.callback = [this, remaining](Request&) {
              if (--(*remaining) == 0) {
                m_done_count++;
                if (m_global_sync_wait && m_sync_barrier == remaining) {
                  m_sync_barrier = nullptr;
                }
              }
            };
          }
          if (m_global_sync_wait && (t.type_id == Request::Type::RD_MAC || t.type_id == Request::Type::RD_AF)) {
            m_sync_barrier = remaining;
          }
          m_has_pending_aim = true;
        }
        request_sent = m_memory_system->send(m_pending_aim_reqs);
      }

      if (request_sent) {
        m_pending_aim_reqs.clear();
        m_has_pending_aim = false;
        /* This used to wrap to the start of the trace, which did not
         * show while the run stopped at the last send; now that the run waits for the
         * device, wrapping made it replay for ever.  The guard at the top of tick()
         * stops it once the index passes the end. */
        m_curr_trace_idx++;
        m_trace_count++;
        m_wait = m_gap;
      }

      // TODO: Handle rejected requests assuming Instruction set register (ISR) FSM
      // Do we have to handle for each channel?
      // else {}
    };

    /* This used to report finished as soon as the last request had
     * been handed over, so the run stopped before the device had done the work and
     * total_simulation_cycles was just the time it took to offer the requests.  It
     * now also waits for them to complete, which the controller reports through each
     * request's callback. */
    bool is_finished() override {
      if (m_cent_exact_match) {
        return m_curr_trace_idx >= m_trace.size() && m_host_req_queue.empty() && m_stalled_reqs == 0;
      }
      return m_trace_count >= m_trace_length && m_done_count >= m_trace_count;
    };

  private:
    IAddrMapper* m_addr_mapper = nullptr;
    std::vector<Trace> m_trace;
    
    uint m_gap = 0;              // ticks to wait between requests
    uint m_wait = 0;
    size_t m_trace_length = 0;
    size_t m_curr_trace_idx = 0;
    size_t m_trace_count = 0;
    size_t m_done_count = 0;     // lines the device has finished
    std::vector<Request> m_pending_aim_reqs;
    bool m_has_pending_aim = false;
    bool m_global_sync_wait = false;
    std::shared_ptr<int> m_sync_barrier = nullptr;
    bool m_cent_exact_match = false;
    int m_num_channels = 0;
    std::queue<Trace> m_host_req_queue;
    std::vector<std::queue<Request>> m_remaining_reqs;
    int m_stalled_reqs = 0;

    void tick_cent_exact() {
      if (m_curr_trace_idx < m_trace.size()) {
        m_host_req_queue.push(m_trace[m_curr_trace_idx++]);
      }
      bool was_remaining = false;
      bool is_remaining = false;
      for (int ch = 0; ch < m_num_channels; ch++) {
        while (!m_remaining_reqs[ch].empty()) {
          was_remaining = true;
          if (!m_memory_system->send(m_remaining_reqs[ch].front())) {
            is_remaining = true;
            break;
          }
          m_remaining_reqs[ch].pop();
        }
      }
      if (m_stalled_reqs == 0) {
        if (was_remaining) {
          if (!is_remaining) {
            m_host_req_queue.pop();
          }
        } else if (!m_host_req_queue.empty()) {
          const Trace& host_req = m_host_req_queue.front();
          bool all_sent = true;
          if (host_req.is_nop || host_req.type_id == Request::Type::EWADD) {
            m_host_req_queue.pop();
            return;
          } else if (host_req.is_sync || host_req.is_eoc) {
            for (int ch = 0; ch < m_num_channels; ch++) {
              Request r(false, -1, -2);
              r.is_sync = true;
              r.addr_h = {ch, -1, -1, -1, -1};
              r.callback = [this](Request&) {
                if (--m_stalled_reqs == 0) {
                  m_host_req_queue.pop();
                }
              };
              m_stalled_reqs++;
              if (!m_memory_system->send(r)) {
                m_remaining_reqs[ch].push(r);
                all_sent = false;
              }
            }
          } else if (!host_req.is_aim) {
            Request rw_req(host_req.addr, host_req.type_id);
            m_addr_mapper->apply(rw_req);
            int ch = rw_req.addr_h[0];
            if (!m_memory_system->send(rw_req)) {
              m_remaining_reqs[ch].push(rw_req);
              all_sent = false;
            }
          } else {
            bool is_blocking = (host_req.type_id == Request::Type::RD_MAC || host_req.type_id == Request::Type::RD_AF);
            for (int i = 0; i < host_req.opsize; i++) {
              Trace step = host_req;
              if (host_req.aim_num_banks == 1) {
                step.addr = (host_req.addr & ~((Addr_t)0x3F << 5)) | ((Addr_t)(i % 64) << 5);
              } else {
                step.col_addr = (host_req.col_addr + i) % 64;
              }
              auto reqs = convert_aim_pkt_trace_to_aim_reqs(step);
              for (auto& r : reqs) {
                m_addr_mapper->apply(r);
                int ch = r.addr_h[0];
                if (is_blocking) {
                  r.callback = [this](Request&) {
                    if (--m_stalled_reqs == 0) {
                      m_host_req_queue.pop();
                    }
                  };
                  m_stalled_reqs++;
                }
                if (!m_memory_system->send(r)) {
                  m_remaining_reqs[ch].push(r);
                  all_sent = false;
                }
              }
            }
          }
          if (m_stalled_reqs == 0 && all_sent) {
            m_host_req_queue.pop();
          }
        }
      }
    };
    
    Logger_t m_logger;
  
  private:
    void init_trace(const std::string& file_path_str) {
      fs::path trace_path(file_path_str);
      if (!fs::exists(trace_path)) {
        throw ConfigurationError("Trace {} does not exist!", file_path_str);
      }
      std::ifstream trace_file(trace_path);
      if (!trace_file.is_open()) {
        throw ConfigurationError("Trace {} cannot be opened!", file_path_str);
      }

      std::string line;
      while (std::getline(trace_file, line)) {
        if (line[0] == '#' || line.empty()){
          continue; // comment or empty line
        }

        std::vector<std::string> tokens;
        tokenize(tokens, line, " ");
        Trace trace_entry {};

        if (tokens.empty()) continue;

        if (tokens[0] == "R") {
          trace_entry.type_id = Request::Type::Read;
          trace_entry.aim_num_banks = -1;
        } else if (tokens[0] == "W") {
          trace_entry.type_id = Request::Type::Write;
          trace_entry.aim_num_banks = -1;
        } else if (tokens[0] == "MAC_SBK") {
          trace_entry.type_id = Request::Type::MAC_SBK;
          trace_entry.aim_num_banks = 1;
        } else if (tokens[0] == "AF_SBK") {
          trace_entry.type_id = Request::Type::AF_SBK;
          trace_entry.aim_num_banks = 1;
        } else if (tokens[0] == "COPY_BKGB") {
          trace_entry.type_id = Request::Type::COPY_BKGB;
          trace_entry.aim_num_banks = 1;
        } else if (tokens[0] == "COPY_GBBK") {
          trace_entry.type_id = Request::Type::COPY_GBBK;
          trace_entry.aim_num_banks = 1;
        } else if (tokens[0] == "MAC_4BK_INTRA_BG") {
          trace_entry.type_id = Request::Type::MAC_4BK_INTRA_BG;
          trace_entry.aim_num_banks = 4;
        } else if (tokens[0] == "AF_4BK_INTRA_BG") {
          trace_entry.type_id = Request::Type::AF_4BK_INTRA_BG;
          trace_entry.aim_num_banks = 4;
        } else if (tokens[0] == "EWMUL") {
          trace_entry.type_id = Request::Type::EWMUL;
          trace_entry.aim_num_banks = 4;
        } else if (tokens[0] == "EWADD") {
          trace_entry.type_id = Request::Type::EWADD;
          trace_entry.aim_num_banks = 4;
        } else if (tokens[0] == "MAC_ABK") {
          trace_entry.type_id = Request::Type::MAC_ABK;
          trace_entry.aim_num_banks = 16;
        } else if (tokens[0] == "AF_ABK") {
          trace_entry.type_id = Request::Type::AF_ABK;
          trace_entry.aim_num_banks = 16;
        } else if (tokens[0] == "WR_AFLUT") {
          trace_entry.type_id = Request::Type::WR_AFLUT;
          trace_entry.aim_num_banks = 16;
        } else if (tokens[0] == "WR_BK") {
          trace_entry.type_id = Request::Type::WR_BK;
          trace_entry.aim_num_banks = 16;
        } else if (tokens[0] == "WR_GB") {
          trace_entry.type_id = Request::Type::WR_GB;
          trace_entry.aim_num_banks = 0;
        } else if (tokens[0] == "WR_MAC") {
          trace_entry.type_id = Request::Type::WR_MAC;
          trace_entry.aim_num_banks = 0;
        } else if (tokens[0] == "WR_BIAS") {
          trace_entry.type_id = Request::Type::WR_BIAS;
          trace_entry.aim_num_banks = 0;
        } else if (tokens[0] == "RD_MAC") {
          trace_entry.type_id = Request::Type::RD_MAC;
          trace_entry.aim_num_banks = 0;
        } else if (tokens[0] == "RD_AF") {
          trace_entry.type_id = Request::Type::RD_AF;
          trace_entry.aim_num_banks = 0;
        } else if (tokens[0] == "SYNC") {
          trace_entry.is_sync = true;
          trace_entry.is_aim = false;
          trace_entry.aim_num_banks = -2;
        } else if (tokens[0] == "EOC") {
          trace_entry.is_eoc = true;
          trace_entry.is_aim = false;
          trace_entry.aim_num_banks = -2;
        } else if (tokens[0] == "NOP") {
          trace_entry.is_nop = true;
          trace_entry.is_aim = false;
          trace_entry.aim_num_banks = -2;
        } else {
          throw ConfigurationError("Trace {} format invalid!", file_path_str);
        }
        // else if (tokens[0] == "MAC_4BK_INTER_BG") {
        //   trace_entry.type_id = Request::Type::MAC_4BK_INTER_BG;
        //   trace_entry.aim_num_banks = 4;
        // } else if (tokens[0] == "AF_4BK_INTER_BG") {
        //   trace_entry.type_id = Request::Type::AF_4BK_INTER_BG;
        //   trace_entry.aim_num_banks = 4;
        // } 
        
        switch (trace_entry.aim_num_banks) {
          case -2:
            break;
          case -1:
            trace_entry.is_aim = false;
            trace_entry.addr = std::stoll(tokens[1]);
            break;
          case 0:
            trace_entry.is_aim = true;
            trace_entry.ch_mask = static_cast<uint32_t>(std::stoul(tokens[1], nullptr, 0));
            if (tokens.size() >= 3) trace_entry.opsize = std::stoi(tokens[2]);
            break;
          case 1:
            trace_entry.is_aim = true;
            trace_entry.ch_mask = static_cast<uint32_t>(std::stoul(tokens[1], nullptr, 0));
            trace_entry.addr = std::stoll(tokens[7]);
            if (tokens.size() >= 9) trace_entry.opsize = std::stoi(tokens[8]);
            break;
          case 4:
            trace_entry.is_aim = true;
            trace_entry.ch_mask = static_cast<uint32_t>(std::stoul(tokens[1], nullptr, 0));
            trace_entry.rank_addr = static_cast<uint16_t>(std::stoi(tokens[2]));
            trace_entry.pch_addr = static_cast<uint16_t>(std::stoi(tokens[3]));
            trace_entry.bank_addr_or_mask = static_cast<uint16_t>(std::stoi(tokens[4]));
            trace_entry.row_addr = static_cast<uint32_t>(std::stoi(tokens[5]));
            trace_entry.col_addr = static_cast<uint16_t>(std::stoi(tokens[6]));
            if (tokens.size() >= 8) trace_entry.opsize = std::stoi(tokens[7]);
            break;
          case 16:
            trace_entry.is_aim = true;
            trace_entry.ch_mask = static_cast<uint32_t>(std::stoul(tokens[1], nullptr, 0));
            trace_entry.rank_addr = static_cast<uint16_t>(std::stoi(tokens[2]));
            trace_entry.pch_addr = static_cast<uint16_t>(std::stoi(tokens[3]));
            trace_entry.bank_addr_or_mask = static_cast<uint16_t>(std::stoi(tokens[4]));
            trace_entry.row_addr = static_cast<uint32_t>(std::stoi(tokens[5]));
            trace_entry.col_addr = static_cast<uint16_t>(std::stoi(tokens[6]));
            if (tokens.size() >= 8) trace_entry.opsize = std::stoi(tokens[7]);
            break;
          default: break;
        }

        m_trace.push_back(trace_entry);
      }

      trace_file.close();
      m_trace_length = m_trace.size();
    };

    std::vector<Request> convert_aim_pkt_trace_to_aim_reqs(const Trace& t) {
      // Convert addresses of the trace to that of the request.
      std::vector<Addr_t> aim_req_addrs = m_addr_mapper->convert_pkt_addr(t);
      // Initialize the request
      std::vector<Request> aim_reqs(aim_req_addrs.size(), Request(t.is_aim, t.type_id, t.aim_num_banks));
      // Copy aim_req and assign address for each
      for (int i = 0; i < aim_req_addrs.size(); i++) {
        aim_reqs[i].addr = aim_req_addrs[i];
      }
      return aim_reqs;
    };

};

}        // namespace Ramulator
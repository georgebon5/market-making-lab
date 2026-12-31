#include "json_writer.hpp"
#include <fstream>
#include <sstream>
#include <string>

namespace mml {

// Escape a string for safe JSON embedding (handles \, ", and control chars)
static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (char c : s) {
        if (c == '"')       { out += "\\\""; }
        else if (c == '\\') { out += "\\\\"; }
        else if (c == '\n') { out += "\\n";  }
        else if (c == '\r') { out += "\\r";  }
        else if (c == '\t') { out += "\\t";  }
        else                { out += c;      }
    }
    return out;
}

static std::string fmt_double(double v) {
    std::ostringstream ss;
    ss << v;
    return ss.str();
}

std::string scenarios_to_json(
    const std::vector<std::pair<std::string, std::vector<StrategyStats>>>& scenarios,
    int n_episodes)
{
    std::string out;
    out += "{\n";
    out += "  \"n_episodes\": " + std::to_string(n_episodes) + ",\n";
    out += "  \"scenarios\": {\n";

    for (std::size_t si = 0; si < scenarios.size(); ++si) {
        const auto& [label, stats] = scenarios[si];
        out += "    \"" + json_escape(label) + "\": [\n";

        for (std::size_t ri = 0; ri < stats.size(); ++ri) {
            const auto& r = stats[ri];
            out += "      {\n";
            out += "        \"name\": \""        + json_escape(r.name)              + "\",\n";
            out += "        \"mean_pnl\": "       + fmt_double(r.mean_pnl)           + ",\n";
            out += "        \"std_pnl\": "        + fmt_double(r.std_pnl)            + ",\n";
            out += "        \"sharpe\": "         + fmt_double(r.sharpe)             + ",\n";
            out += "        \"p10\": "            + fmt_double(r.p10)                + ",\n";
            out += "        \"p90\": "            + fmt_double(r.p90)                + ",\n";
            out += "        \"mean_drawdown\": "  + fmt_double(r.mean_drawdown)      + ",\n";
            out += "        \"fill_rate\": "      + fmt_double(r.fill_rate)          + ",\n";
            out += "        \"n_hit_cap\": "      + std::to_string(r.n_hit_cap)      + "\n";
            out += "      }";
            if (ri + 1 < stats.size()) out += ",";
            out += "\n";
        }

        out += "    ]";
        if (si + 1 < scenarios.size()) out += ",";
        out += "\n";
    }

    out += "  }\n";
    out += "}\n";
    return out;
}

bool write_json_file(const std::string& path,
                     const std::vector<std::pair<std::string, std::vector<StrategyStats>>>& scenarios,
                     int n_episodes)
{
    std::ofstream f(path);
    if (!f.is_open()) return false;
    f << scenarios_to_json(scenarios, n_episodes);
    return f.good();
}

} // namespace mml

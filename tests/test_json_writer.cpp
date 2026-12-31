#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include "json_writer.hpp"
#include "metrics.hpp"
#include <string>

// ── json_writer ───────────────────────────────────────────────────────────────

TEST_CASE("json_writer: empty scenarios produces valid skeleton", "[json_writer]") {
    std::vector<std::pair<std::string, std::vector<mml::StrategyStats>>> empty;
    std::string json = mml::scenarios_to_json(empty, 100);

    REQUIRE(json.find("\"n_episodes\": 100") != std::string::npos);
    REQUIRE(json.find("\"scenarios\"") != std::string::npos);
    REQUIRE(json.front() == '{');
    REQUIRE(json.back() == '\n');
}

TEST_CASE("json_writer: n_episodes is written correctly", "[json_writer]") {
    std::vector<std::pair<std::string, std::vector<mml::StrategyStats>>> scenarios;
    mml::StrategyStats s;
    s.name = "TestStrategy";
    s.mean_pnl = 1234.5;
    s.sharpe = 1.23;
    scenarios.emplace_back("Scenario1", std::vector<mml::StrategyStats>{s});

    std::string json = mml::scenarios_to_json(scenarios, 200);
    REQUIRE(json.find("\"n_episodes\": 200") != std::string::npos);
}

TEST_CASE("json_writer: strategy name appears in output", "[json_writer]") {
    mml::StrategyStats s;
    s.name = "MyStrategyName";
    s.mean_pnl = 999.0;

    std::vector<std::pair<std::string, std::vector<mml::StrategyStats>>> scenarios;
    scenarios.emplace_back("TestScenario", std::vector<mml::StrategyStats>{s});

    std::string json = mml::scenarios_to_json(scenarios, 50);
    REQUIRE(json.find("\"MyStrategyName\"") != std::string::npos);
}

TEST_CASE("json_writer: scenario label appears in output", "[json_writer]") {
    std::vector<std::pair<std::string, std::vector<mml::StrategyStats>>> scenarios;
    scenarios.emplace_back("Baseline (normal market)", std::vector<mml::StrategyStats>{});

    std::string json = mml::scenarios_to_json(scenarios, 100);
    REQUIRE(json.find("Baseline (normal market)") != std::string::npos);
}

TEST_CASE("json_writer: special characters in name are escaped", "[json_writer]") {
    mml::StrategyStats s;
    s.name = "Strategy with \"quotes\" and \\backslash";

    std::vector<std::pair<std::string, std::vector<mml::StrategyStats>>> scenarios;
    scenarios.emplace_back("Test", std::vector<mml::StrategyStats>{s});

    std::string json = mml::scenarios_to_json(scenarios, 10);
    // The escaped form should appear, not the raw quote
    REQUIRE(json.find("\\\"quotes\\\"") != std::string::npos);
    REQUIRE(json.find("\\\\backslash") != std::string::npos);
}

TEST_CASE("json_writer: multiple strategies in one scenario", "[json_writer]") {
    mml::StrategyStats s1, s2;
    s1.name = "Alpha"; s1.mean_pnl = 100.0;
    s2.name = "Beta";  s2.mean_pnl = 200.0;

    std::vector<std::pair<std::string, std::vector<mml::StrategyStats>>> scenarios;
    scenarios.emplace_back("S1", std::vector<mml::StrategyStats>{s1, s2});

    std::string json = mml::scenarios_to_json(scenarios, 50);
    REQUIRE(json.find("\"Alpha\"") != std::string::npos);
    REQUIRE(json.find("\"Beta\"")  != std::string::npos);
}

TEST_CASE("json_writer: multiple scenarios in output", "[json_writer]") {
    mml::StrategyStats s;
    s.name = "S"; s.mean_pnl = 0.0;

    std::vector<std::pair<std::string, std::vector<mml::StrategyStats>>> scenarios;
    scenarios.emplace_back("Scenario A", std::vector<mml::StrategyStats>{s});
    scenarios.emplace_back("Scenario B", std::vector<mml::StrategyStats>{s});

    std::string json = mml::scenarios_to_json(scenarios, 100);
    REQUIRE(json.find("Scenario A") != std::string::npos);
    REQUIRE(json.find("Scenario B") != std::string::npos);
}

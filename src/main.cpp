// Reads "train dataset" and "test dataset" sections from stdin, prints one prediction per test row.
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "recommender.hpp"

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    Recommender model;
    std::vector<std::pair<int, int>> queries;
    bool training = true;

    std::string line;
    while (std::getline(std::cin, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line == "train dataset") { training = true; continue; }
        if (line == "test dataset") { training = false; continue; }

        std::istringstream fields(line);
        int user, item;
        double rating;
        if (!(fields >> user >> item)) continue;  // blank or malformed line
        if (!training) {
            queries.emplace_back(user, item);
        } else if (fields >> rating) {
            model.add_rating(user, item, rating);
        }
    }

    model.fit();
    std::cout << std::fixed << std::setprecision(3);
    for (const auto& [user, item] : queries) std::cout << model.predict(user, item) << '\n';
}

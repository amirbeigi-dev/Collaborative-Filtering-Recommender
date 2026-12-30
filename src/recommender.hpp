// User-based collaborative filtering on what is left after user and item averages are removed.
#pragma once

#include <algorithm>
#include <cmath>
#include <unordered_map>
#include <vector>

struct UserData {
    std::unordered_map<int, double> ratings;   // item -> raw rating
    std::unordered_map<int, double> adjusted;  // item -> rating minus its baseline
    double offset = 0.0;  // how far this user rates above or below the average
    double norm = 0.0;  // length of the adjusted vector
};

// Dot product over shared items, divided by the full vector lengths.
inline double similarity(const UserData& a, const UserData& b) {
    if (a.norm == 0.0 || b.norm == 0.0) return 0.0;

    // Walk the smaller map and look items up in the larger one.
    const auto& smaller = a.adjusted.size() < b.adjusted.size() ? a.adjusted : b.adjusted;
    const auto& larger = a.adjusted.size() < b.adjusted.size() ? b.adjusted : a.adjusted;

    double dot = 0.0;
    for (const auto& [item, value] : smaller) {
        if (auto it = larger.find(item); it != larger.end()) dot += value * it->second;
    }
    return dot / (a.norm * b.norm);
}

class Recommender {
public:
    void add_rating(int user, int item, double rating) {
        users_[user].ratings[item] = rating;
    }

    // Computes baselines, adjusted ratings and the item -> users index. Call once after loading.
    void fit() {
        double sum = 0.0;
        std::size_t count = 0;
        items_.clear();

        for (const auto& [id, user] : users_) {
            for (const auto& [item, rating] : user.ratings) {
                sum += rating;
                min_rating_ = count == 0 ? rating : std::min(min_rating_, rating);
                max_rating_ = count == 0 ? rating : std::max(max_rating_, rating);
                ++count;
                items_[item].users.push_back(id);
            }
        }
        if (count == 0) return;
        global_mean_ = sum / static_cast<double>(count);

        // Damping pulls the offset of an item or user with few ratings towards zero.
        for (auto& [item, data] : items_) {
            double total = 0.0;
            for (int id : data.users) total += users_.at(id).ratings.at(item) - global_mean_;
            data.offset = total / (static_cast<double>(data.users.size()) + kDamping);
        }
        for (auto& [id, user] : users_) {
            double total = 0.0;
            for (const auto& [item, rating] : user.ratings) {
                total += rating - global_mean_ - items_.at(item).offset;
            }
            user.offset = total / (static_cast<double>(user.ratings.size()) + kDamping);

            double squares = 0.0;
            for (const auto& [item, rating] : user.ratings) {
                const double rest = rating - global_mean_ - user.offset - items_.at(item).offset;
                user.adjusted[item] = rest;
                squares += rest * rest;
            }
            user.norm = std::sqrt(squares);
        }
    }

    double predict(int user_id, int item_id) const {
        const auto user = users_.find(user_id);
        const auto item = items_.find(item_id);

        double prediction = global_mean_;
        if (user != users_.end()) prediction += user->second.offset;
        if (item != items_.end()) prediction += item->second.offset;

        if (user != users_.end() && item != items_.end()) {
            double numerator = 0.0, denominator = 0.0;
            for (int other_id : item->second.users) {
                if (other_id == user_id) continue;
                const UserData& other = users_.at(other_id);
                const double weight = similarity(user->second, other);
                if (weight > kMinSimilarity) {
                    numerator += weight * other.adjusted.at(item_id);
                    denominator += weight;
                }
            }
            // The extra term keeps one or two weak neighbours from moving the prediction far.
            prediction += numerator / (denominator + kShrinkage);
        }
        // Keep the prediction inside the rating scale seen in training.
        return has_ratings() ? std::clamp(prediction, min_rating_, max_rating_) : global_mean_;
    }

private:
    struct ItemData {
        std::vector<int> users;  // who rated it
        double offset = 0.0;
    };

    static constexpr double kMinSimilarity = 0.05;
    static constexpr double kDamping = 5.0;
    static constexpr double kShrinkage = 0.5;

    bool has_ratings() const { return !items_.empty(); }

    std::unordered_map<int, UserData> users_;
    std::unordered_map<int, ItemData> items_;
    double global_mean_ = 3.0;
    double min_rating_ = 0.0;
    double max_rating_ = 0.0;
};

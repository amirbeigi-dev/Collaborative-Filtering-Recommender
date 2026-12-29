// User-based collaborative filtering with mean-centred cosine (Pearson-style) similarity.
#pragma once

#include <algorithm>
#include <cmath>
#include <unordered_map>
#include <vector>

struct UserData {
    std::unordered_map<int, double> ratings;   // item -> raw rating
    std::unordered_map<int, double> adjusted;  // item -> rating minus the user's mean
    double mean = 0.0;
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

    // Computes means, adjusted ratings and the item -> users index. Call once after loading.
    void fit() {
        double sum = 0.0;
        std::size_t count = 0;
        item_to_users_.clear();

        for (auto& [id, user] : users_) {
            double user_sum = 0.0;
            for (const auto& [item, rating] : user.ratings) {
                user_sum += rating;
                min_rating_ = count == 0 ? rating : std::min(min_rating_, rating);
                max_rating_ = count == 0 ? rating : std::max(max_rating_, rating);
                ++count;
                item_to_users_[item].push_back(id);
            }
            sum += user_sum;
            user.mean = user_sum / static_cast<double>(user.ratings.size());

            double squares = 0.0;
            for (const auto& [item, rating] : user.ratings) {
                const double centred = rating - user.mean;
                user.adjusted[item] = centred;
                squares += centred * centred;
            }
            user.norm = std::sqrt(squares);
        }
        if (count > 0) global_mean_ = sum / static_cast<double>(count);
    }

    double predict(int user_id, int item_id) const {
        const auto user_it = users_.find(user_id);
        if (user_it == users_.end()) return global_mean_;

        const UserData& user = user_it->second;
        const double fallback = 0.7 * user.mean + 0.3 * global_mean_;

        const auto raters = item_to_users_.find(item_id);
        if (raters == item_to_users_.end()) return fallback;

        double numerator = 0.0, denominator = 0.0;
        for (int other_id : raters->second) {
            if (other_id == user_id) continue;
            const UserData& other = users_.at(other_id);
            const double weight = similarity(user, other);
            if (weight > kMinSimilarity) {
                numerator += weight * other.adjusted.at(item_id);
                denominator += weight;
            }
        }
        if (denominator == 0.0) return fallback;

        // Keep the prediction inside the rating scale seen in training.
        return std::clamp(user.mean + numerator / denominator, min_rating_, max_rating_);
    }

private:
    static constexpr double kMinSimilarity = 0.05;

    std::unordered_map<int, UserData> users_;
    std::unordered_map<int, std::vector<int>> item_to_users_;
    double global_mean_ = 3.0;
    double min_rating_ = 0.0;
    double max_rating_ = 0.0;
};

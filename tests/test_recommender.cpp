#include <cmath>
#include <cstdlib>
#include <iostream>

#include "../src/recommender.hpp"

static void check(bool ok, const char* name) {
    std::cout << (ok ? "ok   " : "FAIL ") << name << '\n';
    if (!ok) std::exit(1);
}
static bool near(double a, double b) { return std::fabs(a - b) < 1e-9; }

int main() {
    {   // Worked by hand: means 3 and 3, similarity 0.5, neighbour rates item 3 two above its mean.
        Recommender m;
        m.add_rating(1, 1, 2); m.add_rating(1, 2, 4);
        m.add_rating(2, 1, 1); m.add_rating(2, 2, 3); m.add_rating(2, 3, 5);
        m.fit();
        check(near(m.predict(1, 3), 5.0), "neighbour prediction");
        check(near(m.predict(99, 1), 3.0), "unknown user gets the global mean");
        check(near(m.predict(1, 99), 0.7 * 3 + 0.3 * 3), "unknown item gets the blended mean");
    }
    {   // User 1 has mean 4.5; the neighbour's +2 would give 6.5 without the limit.
        Recommender m;
        m.add_rating(1, 1, 4); m.add_rating(1, 2, 5);
        m.add_rating(2, 1, 1); m.add_rating(2, 2, 3); m.add_rating(2, 3, 5);
        m.fit();
        check(near(m.predict(1, 3), 5.0), "prediction stays inside the rating scale");
    }
    {
        UserData flat, other;
        other.adjusted = {{1, 1.0}};
        other.norm = 1.0;
        check(similarity(flat, other) == 0.0, "a flat user has no similarity");
    }
    {
        Recommender m;
        m.fit();
        check(near(m.predict(1, 1), 3.0), "no training data");
    }
}

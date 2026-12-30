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
    {   // Worked by hand. Mean 3; item offsets -3/7, 1/7, 1/3; user offsets 2/49, -1/168.
        Recommender m;
        m.add_rating(1, 1, 2); m.add_rating(1, 2, 4);
        m.add_rating(2, 1, 1); m.add_rating(2, 2, 3); m.add_rating(2, 3, 5);
        m.fit();
        check(near(m.predict(99, 99), 3.0), "unknown user and item get the global mean");
        check(near(m.predict(99, 1), 3.0 - 3.0 / 7), "unknown user gets the item's offset");
        check(near(m.predict(1, 99), 3.0 + 2.0 / 49), "unknown item gets the user's offset");

        const double a1 = 2 - (3 + 2.0 / 49 - 3.0 / 7), a2 = 4 - (3 + 2.0 / 49 + 1.0 / 7);
        const double b1 = 1 - (3 - 1.0 / 168 - 3.0 / 7), b2 = 3 - (3 - 1.0 / 168 + 1.0 / 7);
        const double b3 = 5 - (3 - 1.0 / 168 + 1.0 / 3);
        const double w = (a1 * b1 + a2 * b2) / (std::hypot(a1, a2) * std::hypot(b1, b2, b3));
        const double expected = 3 + 2.0 / 49 + 1.0 / 3 + (w > 0.05 ? w * b3 / (w + 0.5) : 0.0);
        check(w > 0.05, "the two users count as similar");
        check(near(m.predict(1, 3), expected), "neighbour prediction");
    }
    {   // Everyone rates high except on one item, so an unlimited prediction would pass 5.
        Recommender m;
        for (int user = 1; user <= 20; ++user) {
            for (int item = 1; item <= 20; ++item) m.add_rating(user, item, item == 1 ? 1 : 5);
        }
        m.add_rating(21, 1, 5);
        m.add_rating(21, 2, 5);
        m.fit();
        check(m.predict(21, 3) <= 5.0, "prediction stays inside the rating scale");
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

#include "gtest/gtest.h"
#include "source_hsolver/kernels/accurate_whitener.hpp"
#include "source_hsolver/kernels/certified_full_rank.hpp"
#include "source_hsolver/kernels/incremental_whitener.hpp"
#include "source_hsolver/kernels/overlap_condition.hpp"

#include <cmath>
#include <complex>
#include <vector>

namespace
{
using C = std::complex<double>;
using F = std::complex<float>;

TEST(DiagoDavRankTest, AccurateWhitenerWellConditionedAndIllConditioned)
{
    const int n = 3;
    std::vector<C> s_good(n * n, C(0.0, 0.0));
    for (int i = 0; i < n; ++i)
    {
        s_good[i + i * n] = C(1.0, 0.0);
    }
    std::vector<C> transform;
    EXPECT_FALSE(davidson_rank::make_accurate_whitener(n, n, s_good.data(), transform));

    // Ill-conditioned at float scale (min eigenvalue ~ 1e-8) but well-resolved in double
    std::vector<C> s_ill(n * n, C(0.0, 0.0));
    s_ill[0 + 0 * n] = C(1.0, 0.0);
    s_ill[1 + 1 * n] = C(0.5, 0.0);
    s_ill[2 + 2 * n] = C(1.0e-8, 0.0);
    EXPECT_TRUE(davidson_rank::make_accurate_whitener(n, n, s_ill.data(), transform));
    ASSERT_EQ(transform.size(), static_cast<size_t>(n * n));
    // Verify X^H S_ill X = I regardless of ascending eigenvalue ordering
    std::vector<C> sx(n * n, C(0.0, 0.0)), gram(n * n, C(0.0, 0.0));
    davidson_rank::mm('N', 'N', n, n, n, s_ill.data(), n, transform.data(), n, sx.data(), n);
    davidson_rank::mm('C', 'N', n, n, n, transform.data(), n, sx.data(), n, gram.data(), n);
    for (int j = 0; j < n; ++j)
    {
        for (int i = 0; i < n; ++i)
        {
            const C target = (i == j) ? C(1.0, 0.0) : C(0.0, 0.0);
            EXPECT_NEAR(std::abs(gram[i + j * n] - target), 0.0, 1.0e-11);
        }
    }

    // Indefinite overlap must be rejected
    std::vector<C> s_neg = s_good;
    s_neg[2 + 2 * n] = C(-1.0e-4, 0.0);
    EXPECT_THROW(davidson_rank::make_accurate_whitener(n, n, s_neg.data(), transform), std::runtime_error);
}

TEST(DiagoDavRankTest, IncrementalWhitenerPreservesOrthogonality)
{
    const int nold = 2;
    const int n = 3;
    // S = [[1, 0, 0.2], [0, 1, 0.1i], [0.2, -0.1i, 1.0]]
    std::vector<C> s(n * n, C(0.0, 0.0));
    s[0 + 0 * n] = C(1.0, 0.0);
    s[1 + 1 * n] = C(1.0, 0.0);
    s[2 + 2 * n] = C(1.0, 0.0);
    s[0 + 2 * n] = C(0.2, 0.0);
    s[2 + 0 * n] = C(0.2, 0.0);
    s[1 + 2 * n] = C(0.0, 0.1);
    s[2 + 1 * n] = C(0.0, -0.1);

    std::vector<C> tail;
    ASSERT_TRUE(davidson_rank::make_incremental_whitener(n, n, nold, s.data(), tail));
    ASSERT_EQ(tail.size(), static_cast<size_t>(n * (n - nold)));

    // Verify full X = [I_old, tail] satisfies X^H S X = I
    std::vector<C> x(n * n, C(0.0, 0.0));
    for (int i = 0; i < nold; ++i)
    {
        x[i + i * n] = C(1.0, 0.0);
    }
    for (int i = 0; i < n; ++i)
    {
        x[i + 2 * n] = tail[i];
    }
    std::vector<C> sx(n * n, C(0.0, 0.0)), gram(n * n, C(0.0, 0.0));
    davidson_rank::mm('N', 'N', n, n, n, s.data(), n, x.data(), n, sx.data(), n);
    davidson_rank::mm('C', 'N', n, n, n, x.data(), n, sx.data(), n, gram.data(), n);
    for (int j = 0; j < n; ++j)
    {
        for (int i = 0; i < n; ++i)
        {
            const C target = (i == j) ? C(1.0, 0.0) : C(0.0, 0.0);
            EXPECT_NEAR(std::abs(gram[i + j * n] - target), 0.0, 1.0e-12);
        }
    }
}

TEST(DiagoDavRankTest, CertifiedFullRankSolvesGeneralEigenproblem)
{
    const int n = 3;
    const int requested = 2;
    std::vector<C> h(n * n, C(0.0, 0.0));
    std::vector<C> s(n * n, C(0.0, 0.0));
    h[0 + 0 * n] = C(1.5, 0.0);
    h[1 + 1 * n] = C(3.0, 0.0);
    h[2 + 2 * n] = C(6.0, 0.0);
    h[0 + 1 * n] = C(0.2, 0.1);
    h[1 + 0 * n] = C(0.2, -0.1);
    s[0 + 0 * n] = C(1.0, 0.0);
    s[1 + 1 * n] = C(1.0, 0.0);
    s[2 + 2 * n] = C(1.0, 0.0);

    std::vector<float> evals(n, 0.0f);
    std::vector<F> vecs(n * n, F(0.0f, 0.0f));
    EXPECT_NO_THROW(
        davidson_rank::certified_full_rank(n, n, requested, h.data(), s.data(), evals.data(), vecs.data()));
    EXPECT_LT(evals[0], evals[1]);
}
} // namespace

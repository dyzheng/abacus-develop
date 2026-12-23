#ifndef DASSP_MODEL_PROBLEM_H
#define DASSP_MODEL_PROBLEM_H

/**
 * @file dassp_model_problem.h
 * @brief DASSP matrix-model problem used by the standalone solver test.
 *
 * Reproduces the nonlinear on-site Kohn-Sham-like model of
 * tools/mbis_dassp_explore.py:
 *
 *   f(Y)        = 0.5 Tr(H Y) + 0.5 U sum_i Y_ii^2
 *   grad f(Y)   = H + U diag(Y)
 *   X step      = principal p-subspace of the (Hermitian) trial A
 *   P           = X X^H (unit occupation)
 *
 * The constraints Tr(W_a Y) = b_a are supplied by the caller so the toy problems
 * are feasible by construction.
 */

#include <cmath>
#include <limits>
#include <utility>
#include <vector>

#include "source_lcao/module_deltaspin/dassp_solver.h"

namespace dassp
{

class ModelProblem : public DasspProblem
{
  public:
    ModelProblem(Mat H, const double U, const int p)
        : H_(std::move(H)), U_(U), p_(p), n_(static_cast<int>(H_.size()))
    {
    }

    /// Convenience overload for real-valued Hamiltonians.
    ModelProblem(const std::vector<std::vector<double>>& H, const double U,
                 const int p)
        : U_(U), p_(p), n_(static_cast<int>(H.size()))
    {
        H_.assign(n_, std::vector<cd>(n_, cd(0.0, 0.0)));
        for (int i = 0; i < n_; ++i)
        {
            for (int j = 0; j < static_cast<int>(H[i].size()); ++j)
            {
                H_[i][j] = cd(H[i][j], 0.0);
            }
        }
    }

    void set_constraints(std::vector<Mat> W, std::vector<double> b)
    {
        W_ = std::move(W);
        b_ = std::move(b);
    }

    /// Enable/disable the chi_0 density-response metric for the Y step in run().
    void set_metric(const bool enable, const double eps_reg = 1e-8,
                    const double temperature = 0.0)
    {
        use_metric_ = enable;
        metric_eps_reg_ = eps_reg;
        metric_temperature_ = temperature;
    }

    int n() const override { return n_; }
    int p() const override { return p_; }
    const std::vector<Mat>& W() const override { return W_; }
    const std::vector<double>& b() const override { return b_; }

    /// Constraint value Tr(W_a Y) for constraint index @p a.
    double constraint_value(const Mat& Y, const int a) const
    {
        return dassp::constraint_value(W_[a], Y);
    }

    void build_gradient(const Mat& Y, Mat& G) override
    {
        G = H_;
        for (int i = 0; i < n_; ++i)
        {
            G[i][i] += cd(U_ * Y[i][i].real(), 0.0);
        }
    }

    void xstep(const Mat& A, Mat& X, Mat& P, double& gap) override
    {
        // The model has an orthonormal metric S = I; delegate the largest-p /
        // gap / projector logic to the shared tested helper.
        occupied_projector(A, identity_mat(n_), p_, X, P, gap);
    }

    void precondition_gradient(const Mat& Y, const Mat& G, Mat& out) const override
    {
        // Branch: default identity metric preserves the legacy matrix model.
        if (!use_metric_)
        {
            out = G;
            return;
        }
        out = response_metric_apply(H_, Y, G, metric_eps_reg_, metric_temperature_);
    }

  private:
    Mat H_;
    double U_;
    int p_;
    int n_;
    bool use_metric_ = false;
    double metric_eps_reg_ = 1e-8;
    double metric_temperature_ = 0.0;
    std::vector<Mat> W_;
    std::vector<double> b_;
};

} // namespace dassp

#endif

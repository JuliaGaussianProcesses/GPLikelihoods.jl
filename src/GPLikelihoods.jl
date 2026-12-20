module GPLikelihoods

using Distributions
using Functors
using InverseFunctions: InverseFunctions
using LinearAlgebra
using Random
using StatsFuns

export BernoulliLikelihood,
    CategoricalLikelihood,
    GaussianLikelihood,
    HeteroscedasticGaussianLikelihood,
    PoissonLikelihood,
    ExponentialLikelihood,
    GammaLikelihood,
    NegativeBinomialLikelihood
export NBParamI, NBParamII, NBParamPower, NBParamSuccess, NBParamFailure
export Link,
    ChainLink,
    BijectiveSimplexLink,
    ExpLink,
    LogLink,
    InvLink,
    SqrtLink,
    SquareLink,
    LogitLink,
    LogisticLink,
    ProbitLink,
    NormalCDFLink,
    SoftMaxLink
export expected_loglikelihood

# Links
include("links.jl")

# Likelihoods
abstract type AbstractLikelihood end

include("expectations.jl")
include("likelihoods/bernoulli.jl")
include("likelihoods/categorical.jl")
include("likelihoods/gaussian.jl")
include("likelihoods/poisson.jl")
include("likelihoods/gamma.jl")
include("likelihoods/exponential.jl")
include("likelihoods/negativebinomial.jl")

# Functors ≥ 0.5 recurses into every struct by default, while earlier versions only recurse
# into types marked with `@functor`. Make the types without `@functor` leaves, so they have
# no children on every supported Functors version. The `@functor` methods (e.g. for
# `GaussianLikelihood`) are more specific, so they still apply.
for T in (
    AbstractLikelihood,
    AbstractLink,
    NBParam,
    DefaultExpectationMethod,
    AnalyticExpectation,
    GaussHermiteExpectation,
    MonteCarloExpectation,
)
    @eval Functors.functor(::Type{<:$T}, x) = (), _ -> x
end

# TestInterface module
include("TestInterface.jl")

end # module

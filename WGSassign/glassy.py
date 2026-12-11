"""
Get likelihood of assignment
"""

__author__ = "Matt DeSaix"

# libraries
import numpy as np

# Import scripts
from WGSassign import glassy_cy
from WGSassign import emMAF
from WGSassign import utils

# Capability marker for callers that need calibrated/out-of-sample scores and
# must distinguish this correction from older editable installations (which
# may carry the same package version).
LOO_REFERENCE_AF_POLICY = "restore_full_reference_v1"

# log-likelihoods for assignment
# L is the GLs from beagle file (M x (N*2))
# af is the allele frequencies of the reference pops (M x K)
def assignLL(L, af, t):
    ## Initiate variables and containers
    # number of loci
    m = L.shape[0]
    # number of individuals
    n = L.shape[1] // 2
    # number of populations
    k = af.shape[1]
    # loglike matrix, of n x k (rows = individuals, columns = reference pops)
    logl_mat = np.zeros((n,k), dtype=np.float32)
    
    print(str(n) + " individuals to assign to " + str(k) + " populations")
    
    for i in range(n):
        for j in range(k):
            # set log like vector for individual i to pop j
            logl_vec = np.zeros(m, dtype=np.float32)
            # fill vector
            glassy_cy.loglike(L, af, logl_vec, t, i, j)
            # loglike sum
            loglike = np.sum(logl_vec, dtype=float)
            # print("Individual " + str(i) + " done for pop " + str(j))
            # print("Log-likelihood: " + str(loglike))
            # fill output matrix
            logl_mat[i,j] = loglike
    del logl_vec
    return logl_mat

# Leave-one-out likelihoods
def loo(L, af, IDs, t, maf_iter, maf_tole, downsampled_L=None, num_partitions = 1):
    ## Initiate variables and containers
    # number of loci
    m = L.shape[0]
    # number of individuals
    n = L.shape[1] // 2
    # number of populations
    k = af.shape[1]
    # loglike matrix, of n x k (rows = individuals, columns = reference pops)
    logl_mat = np.zeros((n,k), dtype=np.float32)
    logl_parts_mat = np.zeros((n * num_partitions, k), dtype=np.float32)
    
    print(str(n) + " individuals to assign to " + str(k) + " populations")
    if downsampled_L is not None:
        print("Using downsampled GLs for likelihood evaluation in LOO assignment.")

    # Preserve the caller's complete-reference frequencies. Work on one private
    # matrix, replacing/restoring only the focal population's column per fish.
    # Otherwise a previous fish's exclusion can leak into alternative-population
    # scores, making LOO depend on sample order. The caller's matrix must also
    # remain usable for subsequent held-out/query assignment.
    full_af = np.array(af, dtype=np.float32, order="C", copy=True)
    loo_af = full_af.copy()
    # unique reference pops
    pops = np.unique(IDs[:,1])
    if IDs.shape != (n, 2) or k != len(pops) or full_af.shape[0] != m:
        raise ValueError("LOO sample IDs, populations, and frequency dimensions do not match")
    if any(np.sum(IDs[:,1] == pop) < 2 for pop in pops):
        raise ValueError("LOO requires at least two reference individuals per population")
    if downsampled_L is not None and downsampled_L.shape != L.shape:
        raise ValueError("Downsampled LOO likelihood dimensions must match reference data")
    for i in range(n):
        # for each individual, recalculate allele frequency
        i_pop = IDs[i,1]
        # indices of all the individuals in the pop
        pop_index = np.argwhere(IDs[:,1] == i_pop)
        # remove current individual i
        pop_index_except = pop_index[pop_index != i]
        
        L1 = pop_index_except * 2
        L2 = L1 + 1
        L_cat = np.concatenate((L1, L2))
        L_cat_index = np.sort(L_cat, axis = 0).reshape(-1)
        L_pop = np.ascontiguousarray(L[:,L_cat_index])
        af_pop = emMAF.emMAF(L_pop, maf_iter, maf_tole, t)
        # set minimum value for allele frequencies as 1 + the number of individuals sampled
        n_pop = L_pop.shape[1] // 2
        min_val = 1 / (2 * (n_pop + 1))
        max_val = 1 - min_val
        
        af_pop[af_pop < min_val] = min_val
        af_pop[af_pop > max_val] = max_val
        # column index of the allele frequency file (based on unique order of pops)
        pop_col = np.argwhere(pops == i_pop)[0,0]
        # put new allele frequencies in column
        loo_af[:,pop_col] = af_pop
        del L_pop, af_pop
        
        for j in range(k):
            # set log like vector for individual i to pop j
            logl_vec = np.zeros(m, dtype=np.float32)
            # choose which GLs to use (for downsampling test option)
            L_source = downsampled_L if downsampled_L is not None else L
            # fill vector
            glassy_cy.loglike(L_source, loo_af, logl_vec, t, i, j)
            # loglike sum
            
            loglike = np.sum(logl_vec, dtype=float)
            # print("Individual " + str(i) + " done for pop " + str(j))
            # print("Log-likelihood: " + str(loglike))
            # fill output matrix
            logl_mat[i,j] = loglike

            # now, deal with partitioning things
            loglike_parts = utils.partition_loglikes(per_site_ll = logl_vec, partition_count = num_partitions)
            logl_parts_mat[i * num_partitions : (i + 1) * num_partitions, j] = loglike_parts

        # Complete-reference estimates for every other population must be in
        # place before processing the next fish, even when populations interleave.
        loo_af[:,pop_col] = full_af[:,pop_col]

    del logl_vec
    return logl_mat, logl_parts_mat


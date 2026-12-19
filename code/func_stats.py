import numpy as np
import pandas as pd
import scipy.stats as ss
import networkx as nx

from brainsmash.mapgen.stats import nonparp
from brainsmash.mapgen.stats import pearsonr
from brainsmash.mapgen.stats import spearmanr
from brainspace.null_models import SampledSurrogateMaps
from scipy.sparse.csgraph import dijkstra

import math

def cova_indi(data_indi, std):
    '''
    data_indi: should be 1d numpy array
    std: should be standard deviation of the reference poulation
    '''
    node=data_indi.shape[0]
    cova=np.zeros((node,node))
    for i in range(node):
      for j in range(node):
        cova[i,j] = pow(math.exp(pow((data_indi[i] - data_indi[j]),2)/(2*std[i]+2*std[j])), -1)
    return cova

def regional_small_worldness(G):
    """
    Calculate the regional small-world score for each node in graph G.
    
    Parameters:
    G : networkx graph
        The real-world network.
    """
    cluster_score = {}
    path_score = {}
    

    for node in G.nodes():
        # Step 1: Extract the neighborhood of the node (the region)
        neighbors = list(G.neighbors(node))
        subgraph = G.subgraph([node] + neighbors)
        
        # Step 2: Calculate the clustering coefficient and path length for the region (subgraph)
        C_region = nx.average_clustering(subgraph)
        try:
            L_region = nx.average_shortest_path_length(subgraph)
        except nx.NetworkXError:
            # In case the subgraph is disconnected and path length cannot be computed
            L_region = float('inf')  
        cluster_score[node] = C_region
        path_score[node] = L_region
    
    return [cluster_score, path_score]

def regional_small_worldness_3(G, n_iter=10):
    """
    Calculate the regional small-world score for each node in graph G.
    
    Parameters:
    G : networkx graph
        The real-world network.
    n_iter : int
        Number of iterations to average random graphs over (for robustness).
        
    Returns:
    regional_scores : dict
        Dictionary where keys are nodes and values are small-world scores (sigma) for each node.
    """
    cluster_score = {}
    path_score = {}
    top_score = {}
    

    for node in G.nodes():
        # Step 1: Extract the neighborhood of the node (the region)
        neighbors = list(G.neighbors(node))
        subgraph = G.subgraph([node] + neighbors)
        
        # Step 2: Calculate the clustering coefficient and path length for the region (subgraph)
        C_region = nx.average_clustering(subgraph)
        try:
            L_region = nx.average_shortest_path_length(subgraph)
        except nx.NetworkXError:
            # In case the subgraph is disconnected and path length cannot be computed
            L_region = float('inf')

        # Step 3: Calculate the clustering coefficient and path length for random graphs
        N = subgraph.number_of_nodes()
        E = subgraph.number_of_edges()

        C_random_vals = []
        L_random_vals = []

        for _ in range(n_iter):
            random_graph = nx.gnm_random_graph(N, E)
            
            # Ensure random graph is connected for path length calculation
            if nx.is_connected(random_graph):
                C_random = nx.average_clustering(random_graph)
                L_random = nx.average_shortest_path_length(random_graph)
            else:
                C_random = 0
                L_random = float('inf')
            
            C_random_vals.append(C_random)
            L_random_vals.append(L_random)
        
        # Average random graph metrics over iterations
        C_random_region = np.mean(C_random_vals)
        L_random_region = np.mean(L_random_vals)

        # Step 4: Calculate the small-world score for the region (node)
        if C_random_region > 0 and L_random_region > 0 and L_region != float('inf'):
            sigma_region = (C_region / C_random_region) / (L_region / L_random_region)
        else:
            sigma_region = float('nan')  # Use NaN for undefined values
        
        # Store the result
        top_score[node] = sigma_region
        cluster_score[node] = C_region
        path_score[node] = L_region
    
    return [cluster_score, path_score, top_score]

def spin_spearman(x,y):
  # x, y should be one array 
  n_surrogate_datasets = 1000

  # Note: number samples must be greater than number neighbors
  num_samples = 25
  num_neighbors = 30
  distance= dijkstra(np.array(pd.read_csv('../data/LeftParcelGeodesicDistmat.txt',
                                          header=None, delimiter=' ')), directed=False)
  distance_idx_sorted = np.argsort(distance, axis=1)
  ssm = SampledSurrogateMaps(ns=num_samples, knn=num_samples, random_state=0,resample=True)
  ssm.fit(distance, distance_idx_sorted)
  x_surrogates = ssm.randomize(x, n_rep=n_surrogate_datasets)
  surrogate_corrs = spearmanr(y, x_surrogates).flatten()
  r_stat = ss.spearmanr(x, y)
  p = nonparp(r_stat[0], surrogate_corrs)
  return [r_stat, p]


def spin_pearson(x,y):
  # x, y should be one array 
  n_surrogate_datasets = 1000

  # Note: number samples must be greater than number neighbors
  num_samples = 25
  num_neighbors = 30
  distance= dijkstra(np.array(pd.read_csv('../data/LeftParcelGeodesicDistmat.txt',
                                          header=None, delimiter=' ')), directed=False)
  distance_idx_sorted = np.argsort(distance, axis=1)
  ssm = SampledSurrogateMaps(ns=num_samples, knn=num_samples, random_state=0,resample=True)
  ssm.fit(distance, distance_idx_sorted)
  x_surrogates = ssm.randomize(x, n_rep=n_surrogate_datasets)
  surrogate_corrs = pearsonr(y, x_surrogates).flatten()
  r_stat = ss.pearsonr(x, y)
  p = nonparp(r_stat[0], surrogate_corrs)
  return [r_stat, p]

class spin_pearson_pair:
  def __init__(self,x,y1,y2):
    n_surrogate_datasets = 1000

  # Note: number samples must be greater than number neighbors
    num_samples = 40
    num_neighbors = 20
    distance = dijkstra(np.array(pd.read_csv('../data/LeftParcelGeodesicDistmat.txt',
                        header=None, delimiter=' ')), directed=False)
    distance_idx_sorted = np.argsort(distance, axis=1)
    ssm = SampledSurrogateMaps(ns=num_samples, knn=num_samples, random_state=0,resample=True)
    ssm.fit(distance, distance_idx_sorted)
    x_surrogates = ssm.randomize(x, n_rep=n_surrogate_datasets)
    self.r1_permut = pearsonr(y1, x_surrogates).flatten()
    self.r2_permut = pearsonr(y2, x_surrogates).flatten()
    r_stat1 = ss.pearsonr(x, y1)[0]
    r_stat2 = ss.pearsonr(x, y2)[0]
    self.spin_p1 = nonparp(r_stat1, self.r1_permut)
    self.spin_p2 = nonparp(r_stat2, self.r2_permut)

rng = np.random.default_rng()
def my_statistic(x, y):
  return ss.pearsonr(x, y)[0]
def res(x,y):
  a = ss.bootstrap((x, y), my_statistic, vectorized=False, paired=True,
                  random_state=rng)
  return a

def se(data):
    error = np.std(data, ddof=1) / np.sqrt(np.size(data))
    return error

def cohen_d(d1,d2):
	# calculate the size of samples
  n1, n2 = len(d1), len(d2)
	# calculate the variance of the samples
  s1, s2 = np.var(d1, ddof=1), np.var(d2, ddof=1)
	# calculate the pooled standard deviation
  s = math.sqrt(((n1 - 1) * s1 + (n2 - 1) * s2) / (n1 + n2 - 2))
	# calculate the means of the samples
  u1, u2 = np.mean(d1), np.mean(d2)
	# calculate the effect size
  return (u1 - u2) / s

def permut(actual, cal, m): # x,y,n_permutations
  test_stat = ss.pearsonr(actual, cal)[0]
  perm = np.array([np.random.permutation(actual) for _ in range(m)])
  naive_corrs = [ss.pearsonr(perm[i], cal)[0] for i in range(m)]
  p = np.sum(np.abs(naive_corrs) > abs(test_stat)) / m
  return p

def partial_r(A, B, C): # A, B, C should be the 1-d array
    AB = ss.pearsonr(A,B)[0]
    AC = ss.pearsonr(A,C)[0]
    BC = ss.pearsonr(B,C)[0]
    partial = AB - AC*BC
    deno = (1-AC*AC) * (1-BC*BC)
    r = partial/pow(deno, 0.5)
    return r

def fdr(p_vals):
    ranked_p_values = ss.rankdata(p_vals)
    fdr = p_vals * len(p_vals) / ranked_p_values
    fdr[fdr > 1] = 1
    return fdr

def pearson_na(x,y):
  import numpy.ma as ma
  a=ma.masked_invalid(x)
  b=ma.masked_invalid(y)
  msk = (~a.mask & ~b.mask)
  rp = ss.pearsonr(a[msk],b[msk])
  return np.append(rp,(msk).sum())

def spearman_na(x,y):
  import numpy.ma as ma
  a=ma.masked_invalid(x)
  b=ma.masked_invalid(y)
  msk = (~a.mask & ~b.mask)
  rp = ss.spearmanr(a[msk],b[msk])
  return np.append(rp,msk.sum())
    

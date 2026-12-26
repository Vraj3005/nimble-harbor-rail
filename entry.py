"""Ripple Rail: a resilient backbone with small, ridership-driven diversions."""
import json
import sys
import numpy as np
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import shortest_path
from scipy.spatial import Delaunay, cKDTree
import networkx as nx


def backbone(points):
    """Prune the mesh by how much a kilometre saved would cost in detour."""
    n = len(points)
    dist = cdist(points, points)
    graph = nx.Graph()
    graph.add_nodes_from(range(n))
    for u, v, w in Delaunay(points).simplices:
        graph.add_edges_from([(int(u), int(v)), (int(u), int(w)), (int(w), int(v))])
    direct = np.maximum(dist, 0.01)
    def evaluate():
        if not nx.is_connected(graph):
            return None
        length = sum(dist[i,j] for i,j in graph.edges)
        bridge = sum(dist[i,j] for i,j in nx.bridges(graph))
        M = nx.to_numpy_array(graph) * dist
        ratio = shortest_path(M, directed=False, method='FW') / direct
        return length, bridge, ratio.sum()/(n*(n-1)), np.mean(np.maximum(0,ratio-1.6)**2)
    while True:
        length, risk, mean, tail = evaluate()
        best = None
        for i,j in sorted(graph.edges()):
            graph.remove_edge(i,j)
            trial = evaluate()
            graph.add_edge(i,j)
            if not trial:
                continue
            km, exposed, detour, excess = trial
            if exposed > 0.028*km or detour > 1.32:
                continue
            penalty = ((detour-mean)+0.26*(excess-tail)+0.00065*(exposed-risk))/dist[i,j]
            best = min(best or (float('inf'),i,j),(penalty,i,j))
        if best is None:
            return sorted(graph.edges())
        graph.remove_edge(*best[1:])


def design(city):
    people = np.asarray(city['people'],float)
    peaks = np.asarray(city['peaks'],float)
    xy, weights = people[:,:2], people[:,2]
    weights = weights/weights.sum()
    nodes = list(peaks)
    links = backbone(peaks)
    tree = cKDTree(xy)
    def length(a,b):
        return float(np.linalg.norm(nodes[a]-nodes[b]))
    def served(a,b):
        u,v = nodes[a],nodes[b]
        ids = np.asarray(tree.query_ball_point((u+v)/2, length(a,b)*.5+1.01),dtype=int)
        if not len(ids):
            return ids
        p = xy[ids]-u
        h = v-u
        t = np.clip((p@h)/max(1e-9,h@h),0,1)
        delta = p-t[:,None]*h
        return ids[(delta*delta).sum(axis=1)<.999]
    counts = np.zeros(len(xy),int)
    covers = {}
    for edge in links:
        covers[edge]=served(*edge)
        counts[covers[edge]]+=1
    # Sweep a shallow dogleg across each existing corridor, favouring people
    # not already close to another line. Avoid material detours at each bend.
    for a,b in sorted(links.copy(),key=lambda e:-length(*e)):
        base = length(a,b)
        if base<1.8:
            continue
        counts[covers[a,b]]-=1
        unmet=weights*(counts==0)
        best=unmet[covers[a,b]].sum()
        chosen=None
        h=nodes[b]-nodes[a]
        perp=np.array([-h[1],h[0]])/base
        for frac in (.3,.5,.7):
            for offset in (-.17,-.12,-.07,.07,.12,.17):
                point=nodes[a]+frac*h+perp*offset*min(7,base)
                if max(abs(point))>30:
                    continue
                c=len(nodes)
                nodes.append(point)
                area=np.union1d(served(a,c),served(c,b))
                gain=unmet[area].sum()-.0015*(length(a,c)+length(c,b)-base)
                nodes.pop()
                if gain>best:
                    best,chosen=gain,point
        if chosen is None:
            counts[covers[a,b]]+=1
        else:
            c=len(nodes)
            nodes.append(chosen)
            links.remove((a,b))
            for edge in [(a,c),(c,b)]:
                links.append(edge)
                counts[served(*edge)]+=1
    # Add the best remaining short infill stems, joining dense pockets.
    target=.685+.065*min(1,people[:,2].sum()/7500000)
    for _ in range(130):
        if weights[counts>0].sum()>=target:
            break
        candidates=np.flatnonzero(counts==0)
        candidates=candidates[np.argsort(-weights[candidates],kind='stable')[:240]]
        near=cKDTree(nodes).query(xy[candidates])[1]
        best=0
        choice=None
        for idx,a in zip(candidates,near):
            a=int(a)
            h=xy[idx]-nodes[a]
            point=xy[idx]-.65*h/max(1e-6,np.linalg.norm(h))
            c=len(nodes);nodes.append(point)
            ids=served(a,c)
            benefit=weights[ids[counts[ids]==0]].sum()/(.5+length(a,c))
            nodes.pop()
            if benefit>best:
                best,choice=benefit,(a,point,ids)
        if choice is None:
            break
        a,p,ids=choice
        links.append((a,len(nodes)));nodes.append(p);counts[ids]+=1
    return dict(nodes=np.asarray(nodes).tolist(),links=links,peaks=list(range(len(peaks))))


if __name__=='__main__':
    with open(sys.argv[1]) as f:
        network=design(json.load(f))
    with open(sys.argv[2],'w') as f:
        json.dump(network,f)


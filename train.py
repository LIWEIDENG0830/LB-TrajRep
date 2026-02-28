import sys
import torch
import argparse
import pickle
import time
import numexpr as ne 
from tools import function
from tools import test_methods
from tools.landmark_embedding import LandmarkConfig, embed_traj_list_by_landmarks_gpu, embed_traj_list_by_landmarks_with_se_gpu, sample_landmark_points, embed_traj_list_by_landmarks
from tools.start_end_lb import start_end_lb_gpu


from config.new_config import ConfigClass

import numpy as np


from tools.pivot_selection import PivotSelectConfig, select_pivot_points

def build_true_knn_from_dist(test_distance_matrix: np.ndarray, topk: int = 100) -> np.ndarray:
    """Build ground-truth KNN indices from a query-base distance matrix."""
    return np.argsort(test_distance_matrix, axis=1)[:, :topk].astype(np.int64)

def get_args():
    parser = argparse.ArgumentParser(description="HyperParameters for Traj Embedding")

    parser.add_argument("--network_type",                   type=str,   default="PIVOT", help="network type: PSE|IPSE|PIVOT|LANDMARK")
    parser.add_argument("--loss_type",                      type=str,   default="triplet", help="loss type")
    parser.add_argument("--cnn_feature_distance_type",      type=str,   default="euclidean_sep", help="cnn feature distance type")
    parser.add_argument("--cnntotal_feature_distance_type", type=str,   default="euclidean", help="@Deprecated")
    parser.add_argument("--all_feature_distance_type",      type=str,   default="euclidean", help="all feature distance type")
    parser.add_argument("--sampling_type",                  type=str,   default="distance_sampling1", help="sampling type")
    parser.add_argument("--train_flag",                     type=str,   default="test", help="train flag")
    parser.add_argument("--head_num",                       type=str,   default=1, help="mlp head num")
    parser.add_argument("--area_path",                      type=str,   default="", help="selection area path")
    
    parser.add_argument("--target_size",                    type=int,   default=128, help="mlp target size")
    parser.add_argument("--channel",                        type=int,   default=8, help="channel num")
    parser.add_argument("--sampling_num",                   type=int,   default=1, help="sampling num for each sampling type")
    parser.add_argument("--epoch_num",                      type=int,   default=1000, help="epoch num")
    parser.add_argument("--device",                         type=str,   default="cuda:0", help="device")
    
    parser.add_argument("--learning_rate",                  type=float, default=0.001, help="learning rate")
    parser.add_argument("--train_ratio",                    type=float, default=1, help="train ratio")
    parser.add_argument("--batch_size",                     type=int,   default=128, help="batch size")
    parser.add_argument("--random_seed",                    type=int,   default=666, help="random seed")
    parser.add_argument("--mode",                           type=str,   default="train-directly", help="mode")
    parser.add_argument("--test_epoch",                     type=int,   default=5, help="test epoch")
    parser.add_argument("--print_epoch",                    type=int,   default=1, help="print epoch")
    parser.add_argument("--save_model",                     type=bool,  default=False, help="save model")
    parser.add_argument("--save_model_epoch",               type=int,   default=5, help="save model epoch")

    parser.add_argument("--root_write_path",                type=str,   default="/data3/menghaotian/Landmarks-TrajSim_geo_porto/0_geolife", help="root write path")
    parser.add_argument("--root_read_path",                 type=str,   default="/data3/menghaotian/Landmarks-TrajSim_geo_porto/0_geolife", help="root read path")
    parser.add_argument("--dist_type",                      type=str,   default="dfret", help="distance type: dtw|frechet|haus")

    # -------- landmark / pivot embedding (training-free) --------
    parser.add_argument("--landmark_num",                  type=int,   default=32, help="#pivot/landmark points")
    parser.add_argument("--pivot_strategy",                type=str,   default="point-hard",
                        help="Pivot selection strategy: legacy | point-random | point-fps | point-hard | point-ndcg | point-tightness | point-kmedoids | point-facility | traj-random | traj-fps | traj-tightness")
    parser.add_argument("--landmark_sample",               type=str,   default="random",
                        help="[legacy] landmark sampling method when --pivot_strategy=legacy: random|fps")
    parser.add_argument("--traj_point_subsample",          type=int,   default=0, help="subsample points per traj for embedding (0=disable)")
    parser.add_argument("--landmark_batch",                type=int,   default=2048, help="batch size for embedding computation")

    # point-* pivot selection params
    parser.add_argument("--pivot_pool_per_traj",           type=int,   default=16, help="[point-*] candidate points sampled per trajectory")
    parser.add_argument("--pivot_pool_include_se",         type=int,   default=1, help="[point-*] include start/end points in candidate pool (1/0)")

    # point-hard / point-ndcg (require train distance matrix)
    parser.add_argument("--pivot_select_traj_subsample",   type=int,   default=0, help="[point-hard/point-ndcg] subsample points per traj when computing proxy phi (0=disable)")
    parser.add_argument("--hard_anchors",                  type=int,   default=512, help="[point-hard] #anchors sampled")
    parser.add_argument("--hard_k",                        type=int,   default=50, help="[point-hard] hard region defined by top-k true neighbors")
    parser.add_argument("--hard_pairs_per_anchor",         type=int,   default=5, help="[point-hard] pairs per anchor")
    parser.add_argument("--hard_cand_pool",                type=int,   default=512, help="[point-hard] candidate pool per greedy step")

    parser.add_argument("--ndcg_anchors",                  type=int,   default=256, help="[point-ndcg] #anchors sampled")
    parser.add_argument("--ndcg_eval_k",                   type=int,   default=50, help="[point-ndcg] true top-k neighbors included per anchor")
    parser.add_argument("--ndcg_at",                       type=int,   default=10, help="[point-ndcg] report NDCG@k during selection")
    parser.add_argument("--ndcg_neg",                      type=int,   default=50, help="[point-ndcg] #random negatives per anchor")
    parser.add_argument("--ndcg_cand_pool",                type=int,   default=256, help="[point-ndcg] candidate pool per greedy step")

    # traj-* pivot selection params (requires train distance matrix)
    parser.add_argument("--pivot_point_rule",              type=str,   default="mid", help="[traj-*] map selected pivot trajectories to points: mid|start|end|max_dev")
    # reuse point-tightness
    parser.add_argument("--tight_cand_pool",               type=int,   default=512, help="[traj-tightness] candidate pool size per greedy step")
    parser.add_argument("--tight_num_pairs",               type=int,   default=20000, help="[traj-tightness] sampled pairs for tightness estimation")

    # -------- pivot lower bound (training-free, metric-only) --------
    # parser.add_argument("--pivot_num",                     type=int,   default=128, help="#pivot trajectories")
    # parser.add_argument("--pivot_sample",                  type=str,   default="random", help="random|fps_start_end")

    args = parser.parse_args()

    return args
    

if __name__ == "__main__":
    
    args   = get_args()

    function.setup_seed(args.random_seed)

    train_set, query_set, base_set = function.set_dataset(args.root_read_path)

    traj_list_path         = args.root_read_path + '/traj_list'
    train_dist_matrix_path = args.root_read_path + '/' + args.dist_type + '_train_distance_matrix_result'
    test_dist_matrix_path  = args.root_read_path + '/' + args.dist_type + '_test_distance_matrix_result'
    save_model_path        = args.root_write_path + "/model"

    traj_list = pickle.load(open(traj_list_path, "rb"))
    train_distance_matrix = pickle.load(open(train_dist_matrix_path, 'rb'))
    test_distance_matrix  = pickle.load(open(test_dist_matrix_path, 'rb'))

    # Build config (mainly for consistent logging/output dir structure)
    my_config = ConfigClass(lon_input_size                 = None,
                            lat_input_size                 = None,
                            target_size                    = args.target_size,
                            batch_size                     = args.batch_size,
                            sampling_num                   = args.sampling_num,
                            learning_rate                  = args.learning_rate,
                            epoch_num                      = args.epoch_num,
                            network_type                   = args.network_type,
                            channel                        = args.channel,
                            loss_type                      = args.loss_type,
                            cnn_feature_distance_type      = args.cnn_feature_distance_type,
                            cnntotal_feature_distance_type = args.cnntotal_feature_distance_type,
                            all_feature_distance_type      = args.all_feature_distance_type,
                            sampling_type                  = args.sampling_type,
                            root_write_path                = args.root_write_path,
                            root_read_path                 = args.root_read_path,
                            train_ratio                    = args.train_ratio,
                            mode                           = args.mode,
                            test_epoch                     = args.test_epoch,
                            print_epoch                    = args.print_epoch,
                            save_model                     = args.save_model,
                            save_model_path                = save_model_path,
                            dist_type                      = args.dist_type,
                            device                         = torch.device(args.device),
                            LDS                            = False,
                            FDS                            = False,
                            train_flag                     = args.train_flag,
                            head_num                       = int(args.head_num),
                            area_path                      = args.area_path,
                            train_set                      = train_set,
                            query_set                      = query_set,
                            base_set                       = base_set)

    # ===================== Pivot Lower Bound Baseline =====================
    # Run when mode == 'pivot_lb' OR network_type contains 'PIVOT'
    if "SE"  == args.network_type.upper():
        # split trajectoriesW
        train_traj = traj_list[:train_set]
        query_traj = traj_list[train_set:train_set + query_set]
        base_traj  = traj_list[train_set + query_set:]

        # sample landmark points from (train + base) to avoid using query in transductive way
        pool_traj = train_traj + base_traj
        cfg = LandmarkConfig(
            num_landmarks=args.landmark_num,
            sample_method=args.pivot_strategy,
            traj_point_subsample=(None if args.traj_point_subsample <= 0 else args.traj_point_subsample),
            random_seed=args.random_seed,
        )
        # ---- select pivot/landmark points (train-only, non-transductive) ----
    
        pred_dist_se = start_end_lb_gpu(query_traj, base_traj,device=args.device)
        pred_dist = pred_dist_se
        true_knn = build_true_knn_from_dist(test_distance_matrix, topk=100)
        metrics = test_methods.test_all_print_new(
            query_id_list=list(range(query_set)),
            base_id_list=list(range(base_set)),
            true_knn=true_knn,
            test_distance_matrix=pred_dist,
        )

        print("[SEEmbedding] dist_type={}  landmarks={}  sample={}  subsample={}".format(
            args.dist_type, args.landmark_num, args.pivot_strategy, cfg.traj_point_subsample
        ))
        print("[Eval] R@1={:.4f} R@5={:.4f}  R@10={:.4f}  R@50={:.4f}  R@100={:.4f}  R@10|50={:.4f}".format(
            metrics[0], metrics[1], metrics[2], metrics[3], metrics[4], metrics[5]
        ))
        raise SystemExit(0)
    if args.mode.lower() == "pivot_lb" or "PIVOT" in args.network_type.upper():
        # split trajectories
        train_traj = traj_list[:train_set]
        query_traj = traj_list[train_set:train_set + query_set]
        base_traj  = traj_list[train_set + query_set:]

        # sample landmark points from (train + base) to avoid using query in transductive way
        pool_traj = train_traj + base_traj
        cfg = LandmarkConfig(
            num_landmarks=args.landmark_num,
            sample_method=args.pivot_strategy,
            traj_point_subsample=(None if args.traj_point_subsample <= 0 else args.traj_point_subsample),
            random_seed=args.random_seed,
        )
        # ---- select pivot/landmark points (train-only, non-transductive) ----
        if args.pivot_strategy.lower() == "legacy":
            landmarks = sample_landmark_points(pool_traj, cfg)
        else:
            piv_cfg = PivotSelectConfig(
                strategy=args.pivot_strategy,
                K=args.landmark_num,
                seed=args.random_seed,
                pool_per_traj=args.pivot_pool_per_traj,
                pool_include_start_end=bool(args.pivot_pool_include_se),
                select_traj_subsample=args.pivot_select_traj_subsample,
                hard_anchors=args.hard_anchors,
                hard_k=args.hard_k,
                hard_pairs_per_anchor=args.hard_pairs_per_anchor,
                hard_cand_pool=args.hard_cand_pool,
                ndcg_anchors=args.ndcg_anchors,
                ndcg_eval_k=args.ndcg_eval_k,
                ndcg_at=args.ndcg_at,
                ndcg_neg=args.ndcg_neg,
                ndcg_cand_pool=args.ndcg_cand_pool,
                traj_point_rule=args.pivot_point_rule,
                tight_cand_pool=args.tight_cand_pool,
                tight_num_pairs=args.tight_num_pairs,
                device= args.device,
            )

            landmarks = select_pivot_points(train_traj, piv_cfg, D_train=train_distance_matrix)
            
        base_emb = embed_traj_list_by_landmarks_gpu(
            base_traj,
            landmarks,
            traj_point_subsample=cfg.traj_point_subsample,
            batch_size=1024,
            device=args.device
        )
        
        # embed query/base
        query_emb = embed_traj_list_by_landmarks_gpu(
            query_traj,
            landmarks,
            traj_point_subsample=cfg.traj_point_subsample,
            batch_size=1024,
            device=args.device
        )

        pred_dist = test_methods.pivot_lb_scores_from_phi_gpu(query_emb, base_emb, base_batch_size=1600000,device=args.device)
        true_knn = build_true_knn_from_dist(test_distance_matrix, topk=100)
        metrics = test_methods.test_all_print_new(
            query_id_list=list(range(query_set)),
            base_id_list=list(range(base_set)),
            true_knn=true_knn,
            test_distance_matrix=pred_dist,
        )

        print("[PivotEmbedding] dist_type={}  landmarks={}  sample={}  subsample={}".format(
            args.dist_type, args.landmark_num, args.pivot_strategy, cfg.traj_point_subsample
        ))
        print("[Eval] R@1={:.4f} R@5={:.4f}  R@10={:.4f}  R@50={:.4f}  R@100={:.4f}  R@10|50={:.4f}".format(
            metrics[0], metrics[1], metrics[2], metrics[3], metrics[4], metrics[5]
        ))
        raise SystemExit(0) 

    if args.mode.lower() == "pivot_lb+ISE" or "IPSE" in args.network_type.upper():
        # split trajectories
        train_traj = traj_list[:train_set]
        query_traj = traj_list[train_set:train_set + query_set]
        base_traj  = traj_list[train_set + query_set:]

        # sample landmark points from (train + base) to avoid using query in transductive way
        pool_traj = train_traj + base_traj
        cfg = LandmarkConfig(
            num_landmarks=args.landmark_num,
            sample_method=args.pivot_strategy,
            traj_point_subsample=(None if args.traj_point_subsample <= 0 else args.traj_point_subsample),
            random_seed=args.random_seed,
        )
        # ---- select pivot/landmark points (train-only, non-transductive) ----
        if args.pivot_strategy.lower() == "legacy":
            landmarks = sample_landmark_points(pool_traj, cfg)
        else:
            piv_cfg = PivotSelectConfig(
                strategy=args.pivot_strategy,
                K=args.landmark_num,
                seed=args.random_seed,
                pool_per_traj=args.pivot_pool_per_traj,
                pool_include_start_end=bool(args.pivot_pool_include_se),
                traj_point_rule=args.pivot_point_rule,
                tight_cand_pool=args.tight_cand_pool,
                tight_num_pairs=args.tight_num_pairs,
            )
            landmarks = select_pivot_points(train_traj, piv_cfg, D_train=train_distance_matrix)

        # embed query/base
        base_emb = embed_traj_list_by_landmarks_with_se_gpu(
            base_traj,
            landmarks,
            traj_point_subsample=cfg.traj_point_subsample,
            batch_size=1024,
            device=args.device
        )

        query_emb = embed_traj_list_by_landmarks_with_se_gpu(
            query_traj,
            landmarks,
            traj_point_subsample=cfg.traj_point_subsample,
            batch_size=1024,
            device=args.device
        )
        # compute predicted distance matrix in embedding space
        pred_dist = test_methods.pivot_lb_scores_from_phi_gpu(query_emb, base_emb, base_batch_size=1600000,device=args.device)
        true_knn = build_true_knn_from_dist(test_distance_matrix, topk=100)
        metrics = test_methods.test_all_print_new(
            query_id_list=list(range(query_set)),
            base_id_list=list(range(base_set)),
            true_knn=true_knn,
            test_distance_matrix=pred_dist,
        )

        print("[IPSEEmbedding] dist_type={}  landmarks={}  sample={}  subsample={}".format(
            args.dist_type, args.landmark_num, args.pivot_strategy, cfg.traj_point_subsample
        ))
        print("[Eval] R@1={:.4f} R@5={:.4f}  R@10={:.4f}  R@50={:.4f}  R@100={:.4f}  R@10|50={:.4f}".format(
            metrics[0], metrics[1], metrics[2], metrics[3], metrics[4], metrics[5]
        ))
        raise SystemExit(0) 
    
    if args.mode.lower() == "pivot_lb+se" or "PSE" in args.network_type.upper():
  
        # split trajectories
        train_traj = traj_list[:train_set]
        query_traj = traj_list[train_set:train_set + query_set]
        base_traj  = traj_list[train_set + query_set:]

        # sample landmark points from (train + base) to avoid using query in transductive way
        pool_traj = train_traj + base_traj
        cfg = LandmarkConfig(
            num_landmarks=args.landmark_num,
            sample_method=args.pivot_strategy,
            traj_point_subsample=(None if args.traj_point_subsample <= 0 else args.traj_point_subsample),
            random_seed=args.random_seed,
        )
        # ---- select pivot/landmark points (train-only, non-transductive) ----
        if args.pivot_strategy.lower() == "legacy":
            landmarks = sample_landmark_points(pool_traj, cfg)
        else:
            piv_cfg = PivotSelectConfig(
                strategy=args.pivot_strategy,
                K=args.landmark_num,
                seed=args.random_seed,
                pool_per_traj=args.pivot_pool_per_traj,
                pool_include_start_end=bool(args.pivot_pool_include_se),
                traj_point_rule=args.pivot_point_rule,
                tight_cand_pool=args.tight_cand_pool,
                hard_cand_pool=args.hard_cand_pool,
                tight_num_pairs=args.tight_num_pairs,
                hard_k=args.hard_k,
                device= args.device,
            )
            landmarks = select_pivot_points(train_traj, piv_cfg, D_train=train_distance_matrix)

        # embed query/base
        query_emb = embed_traj_list_by_landmarks_gpu(
            query_traj,
            landmarks,
            traj_point_subsample=cfg.traj_point_subsample,
            batch_size=1024,
            device=args.device
        )
        base_emb = embed_traj_list_by_landmarks_gpu(
            base_traj,
            landmarks,
            traj_point_subsample=cfg.traj_point_subsample,
            batch_size=1024,
            device=args.device
        )

        # compute predicted distance matrix in embedding space


        pred_dist_p = test_methods.pivot_lb_scores_from_phi_gpu(query_emb, base_emb, base_batch_size=1600000,device=args.device)
        pred_dist_se = start_end_lb_gpu(query_traj, base_traj,device=args.device)
        pred_dist = ne.evaluate("where(pred_dist_p > pred_dist_se, pred_dist_p, pred_dist_se)")
        true_knn = build_true_knn_from_dist(test_distance_matrix, topk=100)
        metrics = test_methods.test_all_print_new(
            query_id_list=list(range(query_set)),
            base_id_list=list(range(base_set)),
            true_knn=true_knn,
            test_distance_matrix=pred_dist,
        )
        print("[PSEEmbedding] dist_type={}  landmarks={}  sample={}  subsample={}".format(
            args.dist_type, args.landmark_num, args.pivot_strategy, cfg.traj_point_subsample
        ))
        print("[Eval] R@1={:.4f} R@5={:.4f}  R@10={:.4f}  R@50={:.4f}  R@100={:.4f}  R@10|50={:.4f}".format(
            metrics[0], metrics[1], metrics[2], metrics[3], metrics[4], metrics[5]
        ))
        raise SystemExit(0) 

    # ===================== Landmark Embedding Baseline =====================
    # Run when mode == 'landmark' OR network_type contains 'LANDMARK'
    if args.mode.lower() == "landmark" or "LANDMARK" in args.network_type.upper():
        # split trajectories
        train_traj = traj_list[:train_set]
        query_traj = traj_list[train_set:train_set + query_set]
        base_traj  = traj_list[train_set + query_set:]

        # sample landmark points from (train + base) to avoid using query in transductive way
        pool_traj = train_traj + base_traj
        cfg = LandmarkConfig(
            num_landmarks=args.landmark_num,
            sample_method=args.pivot_strategy,
            traj_point_subsample=(None if args.traj_point_subsample <= 0 else args.traj_point_subsample),
            random_seed=args.random_seed,
        )
        # ---- select pivot/landmark points (train-only, non-transductive) ----
        if args.pivot_strategy.lower() == "legacy":
            landmarks = sample_landmark_points(pool_traj, cfg)
        else:
            piv_cfg = PivotSelectConfig(
                strategy=args.pivot_strategy,
                K=args.landmark_num,
                seed=args.random_seed,
                pool_per_traj=args.pivot_pool_per_traj,
                pool_include_start_end=bool(args.pivot_pool_include_se),
                traj_point_rule=args.pivot_point_rule,
                tight_cand_pool=args.tight_cand_pool,
                tight_num_pairs=args.tight_num_pairs,
            )
            landmarks = select_pivot_points(train_traj, piv_cfg, D_train=train_distance_matrix)

        # embed query/base
        query_emb = embed_traj_list_by_landmarks(
            query_traj,
            landmarks,
            traj_point_subsample=cfg.traj_point_subsample,
            batch_size=args.landmark_batch,
        )
        base_emb = embed_traj_list_by_landmarks(
            base_traj,
            landmarks,
            traj_point_subsample=cfg.traj_point_subsample,
            batch_size=args.landmark_batch,
        )

        # compute predicted distance matrix in embedding space
        pred_dist = test_methods.get_feature_distance(query_emb, base_emb, "allfeature", my_config)
        true_knn = build_true_knn_from_dist(test_distance_matrix, topk=100)
        metrics = test_methods.test_all_print_new(
            query_id_list=list(range(query_set)),
            base_id_list=list(range(base_set)),
            true_knn=true_knn,
            test_distance_matrix=pred_dist,
        )

        print("[LandmarkEmbedding] dist_type={}  landmarks={}  sample={}  subsample={}".format(
            args.dist_type, args.landmark_num, args.pivot_strategy, cfg.traj_point_subsample
        ))
        print("[Eval] R@1={:.4f} R@5={:.4f}  R@10={:.4f}  R@50={:.4f}  R@100={:.4f}  R@10|50={:.4f}".format(
            metrics[0], metrics[1], metrics[2], metrics[3], metrics[4], metrics[5]
        ))
        raise SystemExit(0)

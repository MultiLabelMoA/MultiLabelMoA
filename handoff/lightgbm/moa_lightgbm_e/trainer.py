"""V2.2a 的原始训练函数。"""
import time

import numpy as np
import pandas as pd

from .splits import require

def train_one(lgb,x,yy,features,params,settings):
    """与 v1 使用相同的数据集构造、早停回调、记录口径与种子。"""
    fit=lgb.Dataset(x[0],label=yy[0],feature_name=features)
    inner=lgb.Dataset(x[1],label=yy[1],reference=fit,feature_name=features)
    history={}
    start=time.perf_counter()
    model=lgb.train(params,fit,num_boost_round=settings["num_boost_round"],
        valid_sets=[fit,inner],valid_names=["拟合","内验"],keep_training_booster=True,
        callbacks=[lgb.early_stopping(settings["early_stopping_rounds"],verbose=False),
                   lgb.log_evaluation(settings["log_evaluation"]),lgb.record_evaluation(history)])
    elapsed=time.perf_counter()-start
    fi=history["拟合"]["binary_logloss"]
    iv=history["内验"]["binary_logloss"]
    best=model.best_iteration
    require(best==int(np.argmin(iv))+1 and model.num_trees()>=best
            and model.best_score["内验"]["binary_logloss"]==iv[best-1],"最佳轮和日志不符")
    return model,best,elapsed,pd.DataFrame({"迭代轮次":range(1,len(iv)+1),"拟合 Binary Log Loss":fi,"内验 Binary Log Loss":iv})

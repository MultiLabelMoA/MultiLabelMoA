"""可移植推理内核，亦嵌入 Kaggle Notebook。"""
import argparse
from pathlib import Path
from zipfile import ZipFile
import hashlib
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

GENES=[f"g-{i}" for i in range(772)]
CELLS=[f"c-{i}" for i in range(100)]
GENE_STATS=["Gene_Mean","Gene_Median","Gene_Std","Gene_IQR","Gene_Skew","Gene_Kurtosis","Gene_MeanAbs"]
TIMES=[24,48,72]
DOSES=["D1","D2"]
FEATURES=GENES+GENE_STATS+CELLS+[f"Cell_PC{i:02}" for i in range(1,15)]+[f"cp_time_{i}" for i in TIMES]+[f"cp_dose_{i}" for i in DOSES]


def need(ok,message):
    if not ok:
        raise ValueError(message)


def align_test(test,sample,labels):
    need(test.columns.is_unique and sample.columns.tolist()==["sig_id",*labels],"官方输入列或模板顺序异常")
    need(test.sig_id.notna().all() and sample.sig_id.notna().all() and test.sig_id.is_unique and sample.sig_id.is_unique
         and len(test)==len(sample) and set(test.sig_id)==set(sample.sig_id),"测试与模板编号不一致")
    test=test.set_index("sig_id").loc[sample.sig_id]
    need(test.cp_type.isin(["trt_cp","ctl_vehicle"]).all(),"出现未知处理类型")
    return test


def transform_numeric(raw,params):
    a=raw[GENES].to_numpy(dtype=np.float64)
    c=raw[CELLS].to_numpy(dtype=np.float64)
    need(np.isfinite(a).all() and np.isfinite(c).all(),"原始读数有非有限值")
    q25,med,q75=np.quantile(a,[.25,.5,.75],axis=1,method="linear")
    sd=a.std(axis=1,ddof=1)
    need((sd>0).all(),"出现恒定基因读数，无法计算偏度与峰度")
    gene=np.column_stack([a.mean(axis=1),med,sd,q75-q25,stats.skew(a,axis=1,bias=False),
        stats.kurtosis(a,axis=1,fisher=True,bias=False),np.abs(a).mean(axis=1)])
    mean,scale,center,axes=(np.asarray(params[k],dtype=float) for k in ("Scaler_Mean","Scaler_Scale","PCA_Mean","PCA_Components"))
    need(mean.shape==scale.shape==center.shape==(100,) and axes.shape==(14,100) and (scale>0).all(),"冻结 PCA 参数形状异常")
    projected=np.einsum("ij,kj->ik",(c-mean)/scale,axes)-np.einsum("j,kj->k",center,axes)
    need(raw.cp_time.isin(TIMES).all() and raw.cp_dose.isin(DOSES).all(),"出现未知时间或剂量")
    cond=np.column_stack([raw.cp_time.eq(i) for i in TIMES]+[raw.cp_dose.eq(i) for i in DOSES])
    x=np.ascontiguousarray(np.concatenate([a,gene,c,projected,cond],axis=1))
    need(x.shape==(len(raw),898) and np.isfinite(x).all(),"898 维特征矩阵非法")
    return x


def validate_prob(p,shape):
    need(p.shape==shape and np.isfinite(p).all() and ((p>=0)&(p<=1)).all(),"预测形状或概率非法")


def blend(raw,labels,matrices):
    shape=(len(raw),len(labels))
    need(len(matrices)==5,"须提供五轮概率")
    for matrix in matrices:
        validate_prob(matrix,shape)
    out=np.mean(matrices,axis=0,dtype=np.float64)
    out[raw.cp_type.eq("ctl_vehicle").to_numpy()]=0.0
    validate_prob(out,shape)
    return pd.DataFrame(out,index=raw.index,columns=labels).rename_axis("sig_id").reset_index()


def infer_bundle(bundle,test_path,template_path,output_path):
    """仅使用指定测试数据和私有模型包，不访问互联网。"""
    import lightgbm as lgb

    with ZipFile(bundle) as archive:
        cfg=json.loads(archive.read("inference_config.json"))
        labels=cfg["Labels"]
        raw=align_test(pd.read_csv(test_path,dtype={"sig_id":str}),
                       pd.read_csv(template_path,dtype={"sig_id":str}),labels)
        need(len(cfg["Rounds"])==5 and cfg["Features"]==FEATURES,"模型包轮次或特征有误")
        probs=[]
        for rnd,item in enumerate(cfg["Rounds"]):
            x=transform_numeric(raw,item["Transformer"])
            p=np.empty((len(raw),len(labels)),dtype=np.float64)
            for j,task in enumerate(item["Tasks"]):
                need(task["MoA"]==labels[j],"任务列顺序错误")
                k=task["Used_Trees"]
                if k==0:
                    p[:,j]=task["Prior"]
                    continue
                data=archive.read(task["Bundle_Path"])
                need(hashlib.sha256(data).hexdigest()==task["Bundle_SHA256"],"模型包摘要不匹配")
                model=lgb.Booster(model_str=data.decode("utf8"))
                need(model.num_trees()==k and model.feature_name()==FEATURES,"模型树数或列顺序错误")
                p[:,j]=model.predict(x,num_iteration=k,num_threads=4)
            probs.append(p)
            print(f"第 {rnd} 轮已预测 {len(raw)} 条记录")
    frame=blend(raw,labels,probs)
    frame.to_csv(output_path,index=False)
    print("输出",output_path,tuple(frame.shape))
    return frame


def notebook_main():
    input_root=Path(os.environ.get("MOA_NOTEBOOK_INPUT_ROOT","/kaggle/input"))
    assets=os.environ.get("MOA_ASSET_BUNDLE")
    if assets is None:
        matches=list(input_root.rglob("moa_e_v23_inference_assets.zip"))
        need(len(matches)==1,"请挂载且只挂载一个 V2.3 模型包")
        assets=matches[0]
    tests=os.environ.get("MOA_COMPETITION_DATA")
    if tests is None:
        matches=[p.parent for p in input_root.rglob("test_features.csv")
                 if "lish-moa" in p.parts and (p.parent/"sample_submission.csv").is_file()]
        need(len(matches)==1,"请挂载官方 lish-moa 竞赛数据")
        tests=matches[0]
    folder=Path(tests)
    output=Path(os.environ.get("MOA_NOTEBOOK_OUTPUT","/kaggle/working/submission.csv"))
    infer_bundle(Path(assets),folder/"test_features.csv",folder/"sample_submission.csv",output)


def main():
    parser = argparse.ArgumentParser(description="使用 seed42 E-V2.3 便携模型包生成测试集概率")
    default_bundle = Path(__file__).resolve().parent / "models/seed42/moa_e_v23_inference_assets.zip"
    parser.add_argument("--bundle", type=Path, default=default_bundle, help="便携模型 ZIP")
    parser.add_argument("--test-features", type=Path, required=True, help="官方 test_features.csv")
    parser.add_argument("--sample-submission", type=Path, required=True, help="官方 sample_submission.csv")
    parser.add_argument("--output", type=Path, required=True, help="输出预测 CSV")
    args = parser.parse_args()
    infer_bundle(args.bundle, args.test_features, args.sample_submission, args.output)


if __name__ == "__main__":
    main()

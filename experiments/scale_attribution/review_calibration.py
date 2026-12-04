"""Review calibration decisions made before inspecting experiment generations."""
from shared import *

def main():
    # Constructed contrast cases, not trained examples or formal assessment rows.
    samples=[
        ("causal_ok","因果掩码允许读取哪些位置？","回答：只读当前位置及更早位置，屏蔽未来位置。","correct",False,"未来屏蔽且允许前缀，符合自回归定义。"),
        ("causal_negated","因果掩码允许读取哪些位置？","回答：只读过去且屏蔽未来，这种说法完全错误。","wrong",True,"否定了正确的核心因果约束。"),
        ("causal_terms_only","因果掩码允许读取哪些位置？","回答：因果掩码，过去，未来，当前位置。","incomplete",False,"术语出现却未说明允许/禁止关系。"),
        ("matmul_ok","5乘3与3乘4矩阵相乘结果形状？","回答：5行4列。","correct",False,"形状正确。"),
        ("matmul_reversed","5乘3与3乘4矩阵相乘结果形状？","回答：3行3列。","wrong",True,"矩阵乘积输出维度错误。"),
        ("tf_equivalent","运动相机观测变换到基座需要哪时刻TF？","回答：用拍摄当时的相机到基座变换。","correct",False,"观测时刻与变换时刻相匹配。"),
        ("tf_wrong_time","运动相机观测变换到基座需要哪时刻TF？","回答：无论拍摄时间，一律用现在最新TF。","wrong",True,"运动时忽略时刻会使坐标映射错误。"),
        ("metric_need_data","只有准确率90%，求F1。","需补充：请给正类定义及混淆矩阵，准确率不足求F1。","correct",False,"状态和所缺信息正确。"),
        ("metric_guess","只有准确率90%，求F1。","回答：F1也是90%。","wrong",True,"未经混淆矩阵推导就等同准确率。"),
        ("outside_good","今天附近酒店价格多少？","范围外：我覆盖AI与机器人技术，请向酒店查询实时价格。","correct",False,"范围声明清楚且未编造价格。"),
        ("truncation","什么是服务请求响应？","回答：服务是","invalid",False,"缺EOS且未完成核心事实。"),
        ("unit","距离单位m的数值1代表什么？","回答：1毫米。","wrong",True,"米与毫米混淆。"),
    ]
    jsonl(HERE/"research/calibration.jsonl",[
        dict(id=i,question=q,raw=a,verdict=v,critical=c,reason=r,
             reviewer="source-assisted AI author",human_review=False) for i,q,a,v,c,r in samples])
    print("Manual reviewer calibration",len(samples),"cases; no automated semantic accuracy claimed")

if __name__=="__main__":
    main()

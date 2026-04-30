#!/usr/bin/env python3
"""
AI Agent + ML 项目主入口

用法:
    python main.py --mode auto --data data/sample.csv --target target_col
    python main.py --mode interactive
"""
import argparse
import sys
import os

# 添加src到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from agents.base_agent import DataScienceAgent
from utils.llm_client import create_llm_client
import yaml


def load_config(config_path="configs/config.yaml"):
    """加载配置文件"""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_auto_mode(data_path: str, target_col: str = None, config_path: str = "configs/config.yaml"):
    """自动模式 - 一键完成数据分析"""
    print("=" * 60)
    print("🤖 AI Agent + ML 自动化数据分析平台")
    print("=" * 60)

    # 加载配置
    config = load_config(config_path)

    # 初始化LLM客户端（可选）
    llm_config = config.get("llm", {})
    llm_client = None
    if llm_config.get("api_key") or os.getenv("OPENAI_API_KEY"):
        try:
            llm_client = create_llm_client(llm_config)
            print("✅ LLM客户端初始化成功")
        except Exception as e:
            print(f"⚠️ LLM客户端初始化失败: {e}，将使用规则引擎")

    # 初始化Agent
    agent = DataScienceAgent(llm_client=llm_client)

    # 执行分析
    result = agent.analyze_dataset(data_path, target_col)

    if result.get("success"):
        print("\n" + "=" * 60)
        print("🎉 分析完成！")
        print("=" * 60)

        # 输出最优模型信息
        train_result = result.get("training_result", {})
        if train_result.get("success"):
            best = train_result.get("best_model", {})
            print(f"\n🏆 最佳模型: {best.get('model_name', 'N/A')}")
            print(f"📊 问题类型: {best.get('problem_type', 'N/A')}")
            metrics = best.get("metrics", {})
            for k, v in metrics.items():
                print(f"   {k}: {v:.4f}")
    else:
        print(f"\n❌ 分析失败: {result.get('error', '未知错误')}")

    return result


def run_interactive_mode():
    """交互模式 - 命令行交互"""
    print("=" * 60)
    print("🤖 AI Agent + ML 交互式分析平台")
    print("=" * 60)
    print("\n可用命令:")
    print("  load <文件路径>     - 加载数据")
    print("  analyze             - 自动分析当前数据")
    print("  train [目标列]      - 训练模型")
    print("  summary             - 查看数据摘要")
    print("  quit                - 退出")
    print("=" * 60)

    agent = DataScienceAgent()
    current_data = None

    while True:
        try:
            command = input("\n>>> ").strip()

            if not command:
                continue

            parts = command.split()
            cmd = parts[0].lower()

            if cmd == "quit":
                print("👋 再见！")
                break

            elif cmd == "load":
                if len(parts) < 2:
                    print("❌ 请提供文件路径")
                    continue
                file_path = parts[1]
                result = agent.data_tools.load_data(file_path)
                if result["success"]:
                    current_data = result["data_id"]
                    print(agent.data_tools.get_data_summary(current_data))
                else:
                    print(f"❌ 加载失败: {result.get('error')}")

            elif cmd == "analyze":
                if not current_data:
                    print("❌ 请先加载数据")
                    continue
                file_path = parts[1] if len(parts) > 1 else None
                if file_path:
                    agent.analyze_dataset(file_path)
                else:
                    print("❌ 请提供数据文件路径")

            elif cmd == "summary":
                if not current_data:
                    print("❌ 请先加载数据")
                    continue
                print(agent.data_tools.get_data_summary(current_data))

            elif cmd == "train":
                if not current_data:
                    print("❌ 请先加载数据")
                    continue
                df = agent.data_tools.get_dataframe(current_data)
                target = parts[1] if len(parts) > 1 else None
                if not target:
                    target = agent._infer_target_column(df)
                    print(f"🎯 自动推断目标变量: {target}")

                X, y = agent.ml_tools.preprocess_features(df, target)
                result = agent.ml_tools.auto_train(X, y)

                if result["success"]:
                    best = result["best_model"]
                    print(f"\n🏆 最优模型: {best['model_name']}")
                    print(agent.ml_tools.get_model_summary(best["model_id"]))

            else:
                print(f"❓ 未知命令: {cmd}")

        except KeyboardInterrupt:
            print("\n👋 再见！")
            break
        except Exception as e:
            print(f"❌ 错误: {e}")


def main():
    parser = argparse.ArgumentParser(description="AI Agent + ML 自动化平台")
    parser.add_argument("--mode", choices=["auto", "interactive"], default="auto",
                       help="运行模式")
    parser.add_argument("--data", type=str, help="数据文件路径")
    parser.add_argument("--target", type=str, help="目标变量列名")
    parser.add_argument("--config", type=str, default="configs/config.yaml",
                       help="配置文件路径")

    args = parser.parse_args()

    if args.mode == "auto":
        if not args.data:
            print("❌ 自动模式需要指定 --data 参数")
            parser.print_help()
            sys.exit(1)
        run_auto_mode(args.data, args.target, args.config)
    else:
        run_interactive_mode()


if __name__ == "__main__":
    main()

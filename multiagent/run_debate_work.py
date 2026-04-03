"""
多 Agent 作文评分系统 - 运行示例
"""

import asyncio
import json
import yaml
from pathlib import Path
import sys
import os
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(project_root)
from essay_scoring_agents import (
    MultiAgentEssayScorer,
    EssayPrompt,
    ContentAgent,
    LogicAgent,
    ExpressionAgent,
    ChiefJudgeAgent
)
from llm_adapter import create_llm_client


# 重写 Agent 类以实现实际的 LLM 调用
class RealContentAgent(ContentAgent):
    async def _call_llm(self, message: str) -> str:
        return await self.llm_client.chat(
            system=self.get_system_prompt(),
            user=message,
            temperature=0.7
        )


class RealLogicAgent(LogicAgent):
    async def _call_llm(self, message: str) -> str:
        return await self.llm_client.chat(
            system=self.get_system_prompt(),
            user=message,
            temperature=0.7
        )


class RealExpressionAgent(ExpressionAgent):
    async def _call_llm(self, message: str) -> str:
        return await self.llm_client.chat(
            system=self.get_system_prompt(),
            user=message,
            temperature=0.7
        )


class RealChiefJudgeAgent(ChiefJudgeAgent):
    async def _call_llm(self, message: str) -> str:
        return await self.llm_client.chat(
            system=self.get_system_prompt(),
            user=message,
            temperature=0.7
        )


class RealMultiAgentEssayScorer(MultiAgentEssayScorer):
    """实际可运行的多 Agent 评分系统"""
    
    def __init__(self, llm_client, llm_client_2=None, config=None):
        agent_config = config.get('agents', {})
        # 如果配置中不存在该键，使用默认值 (例如 24, 18, 60 等，取决于 Agent 的类型)
        agent_max_scores = {
            "ContentAgent": agent_config.get('content', {}).get('max_score', 24),
            "LogicAgent": agent_config.get('logic', {}).get('max_score', 18),
            "ExpressionAgent": agent_config.get('expression', {}).get('max_score', 18),
            # ChiefJudgeAgent 的 max_score 必须是前面三个 Agent max_score 的总和
            "ChiefJudgeAgent": (
                agent_config.get('content', {}).get('max_score', 24) +
                agent_config.get('logic', {}).get('max_score', 18) +
                agent_config.get('expression', {}).get('max_score', 18)
            )
        }
        target_word = config['target_word']

        self.content_agent = RealContentAgent(llm_client,max_score=agent_max_scores.get('ContentAgent'),target_word =target_word )
        self.logic_agent = RealLogicAgent(llm_client,max_score=agent_max_scores.get('LogicAgent'),target_word =target_word )
        self.expression_agent = RealExpressionAgent(llm_client,max_score=agent_max_scores.get('ExpressionAgent'),target_word =target_word )
        self.chief_judge_1 = RealChiefJudgeAgent(llm_client,max_score=agent_max_scores.get('ChiefJudgeAgent'))
        self.chief_judge_1.name = "主考官1"
        # self.agent_max_scores = agent_max_scores

        # 第二个主考官使用不同的 LLM 客户端
        self.chief_judge_2 = RealChiefJudgeAgent(llm_client_2 or llm_client,max_score=agent_max_scores.get('ChiefJudgeAgent'))
        self.chief_judge_2.name = "主考官2"
        
        # OCR Agent
        # if ocr_config and ocr_config.get('enabled'):
        from essay_scoring_agents import OCRAgent
        self.ocr_agent = OCRAgent(
            vllm_url=config['ocr']['vllm_url'],
            model=config['ocr'].get('model', ''),
            output_dir=config['out_dir'].get('ocr_dir', ''),
            method = config['method'],
            config = config
        )
        # else:
        #     self.ocr_agent = None
        


def load_config(config_path: str = "config.yaml") -> dict:
    """加载配置文件"""
    config_file = Path(__file__).parent / config_path
    with open(config_file, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


async def score_single_essay(
    essay_text: str = None,
    essay_image: str = None,
    prompt: EssayPrompt = None,
    config: dict = None
) -> dict:
    """
    评分单篇作文
    
    Args:
        essay_text: 作文文本（可选，如果提供图片则可为 None）
        essay_image: 作文图片路径（可选，手写作文）
        prompt: 作文题目
        config: 配置字典
    """
    
    # 创建主 LLM 客户端
    llm_config = config['llm']
    primary_config = llm_config.get('primary', llm_config)  # 兼容旧配置
    
    # 提取所有配置参数
    llm_kwargs = {
        k: v for k, v in primary_config.items() 
        if k not in ['provider', 'api_key', 'model', 'base_url']
    }
    
    llm_client = create_llm_client(
        provider=primary_config['provider'],
        api_key=primary_config.get('api_key'),
        model=primary_config['model'],
        base_url=primary_config.get('base_url'),
        **llm_kwargs
    )
    
    # 创建第二个 LLM 客户端（如果启用）
    llm_client_2 = None
    secondary_config = llm_config.get('secondary')
    if secondary_config and secondary_config.get('enabled', True):
        # 提取所有配置参数
        llm_kwargs_2 = {
            k: v for k, v in secondary_config.items() 
            if k not in ['provider', 'api_key', 'model', 'base_url', 'enabled']
        }
        
        llm_client_2 = create_llm_client(
            provider=secondary_config['provider'],
            api_key=secondary_config.get('api_key'),
            model=secondary_config['model'],
            base_url=secondary_config.get('base_url'),
            **llm_kwargs_2
        )
        print("✓ 双主考官模式已启用")
    else:
        print("ℹ️  单主考官模式")
    
    # 获取 OCR 配置
    # ocr_config = config.get('ocr')
    # if ocr_config and ocr_config.get('enabled') and essay_image:
    #     print("✓ OCR 识别模式已启用")
    
    # 创建评分系统
    scorer = RealMultiAgentEssayScorer(llm_client, llm_client_2, config)
    
    # 执行评分
    collab_config = config['collaboration']
    enable_debate = collab_config.get('enable_debate', False)
    debate_threshold = collab_config.get('debate_threshold', 5.0)
    max_debate_rounds = collab_config.get('max_debate_rounds', 3)
    
    result = await scorer.score_essay(
        essay_text=essay_text,
        essay_image=essay_image,
        prompt=prompt,
        enable_debate=enable_debate,
        debate_threshold=debate_threshold,
        max_debate_rounds=max_debate_rounds
    )
    
    return result


async def batch_score_essays(
    essays: list,
    prompt: EssayPrompt,
    config: dict
) -> list:
    """批量评分作文"""
    
    tasks = [
        score_single_essay(essay['text'], prompt, config)
        for essay in essays
    ]
    
    results = await asyncio.gather(*tasks)
    
    # 添加学生信息
    for i, result in enumerate(results):
        result['student_id'] = essays[i].get('student_id', f'student_{i+1}')
        result['student_name'] = essays[i].get('student_name', f'学生{i+1}')
    
    return results


def print_report(result: dict):
    """打印评分报告"""
    print("\n" + "="*60)
    print("📊 作文评分报告")
    print("="*60)
    
    if 'student_name' in result:
        print(f"\n学生：{result['student_name']} (ID: {result['student_id']})")
    
    print(f"\n【最终得分】{result['final_score']}/{result['max_score']} 分")
    print(f"  - 内容与立意：{result['final_content_score']} 分")
    print(f"  - 逻辑与结构：{result['final_structure_score']} 分")
    print(f"  - 语言与文采：{result['final_expression_score']} 分")
    print(f"  - 作文等级：{result['final_grade']}")
    
    # 显示辩论历史
    if result.get('debate_history'):
        print(f"\n【辩论过程】")
        for record in result['debate_history']:
            print(f"  第{record['round']}轮：主考官1={record['judge1_score']}分，主考官2={record['judge2_score']}分，差异={record['score_diff']}分")
    
    if result['adjustment_reason'] != '无':
        print(f"\n【分数调整说明】\n{result['adjustment_reason']}")
    
    print(f"\n【综合评语】\n{result['final_comments']}")
    
    print("\n" + "-"*60)
    print("📋 专家详细评分")
    print("-"*60)
    
    for agent_type, report in result['detailed_reports'].items():
        # 跳过主考官报告（已在综合评语中显示）
        if agent_type in ['judge1', 'judge2']:
            continue
            
        print(f"\n【{report['agent_name']}】{report['score']}/{report['max_score']} 分")
        print(f"评语：{report['comments']}")
        if report.get('key_points'):
            print("关键点：")
            for point in report['key_points']:
                print(f"  • {point}")
    
    print("\n" + "="*60)


async def main():
    """主函数 - 示例用法"""
    
    # 加载配置
    config = load_config()
    
    # 定义作文题目
    essay_prompt = EssayPrompt(
        title="以'成长'为话题，写一篇不少于800字的作文",
        requirements="立意自定，文体不限（诗歌除外），题目自拟。要求：1) 紧扣主题；2) 结构完整；3) 语言流畅",
        word_limit=800
    )
    
    # 示例作文
    essay_text = """成长的足迹

人生就像一条蜿蜒的小路，我们在这条路上留下了一串串成长的足迹。回首往事，那些深深浅浅的脚印，记录着我们的欢笑与泪水，见证着我们的蜕变与成熟。

记得小时候，我总是依偎在母亲的怀抱里，听她讲那些动人的故事。那时的我，天真烂漫，对这个世界充满了好奇。每当看到蝴蝶在花丛中翩翩起舞，我就会追着它们跑，直到累得气喘吁吁。那时的成长，是简单而快乐的，就像春天里绽放的花朵，充满了生机与活力。

随着年龄的增长，我渐渐明白，成长不仅仅是身体的长高，更是心灵的成熟。上了中学后，学习的压力越来越大，我开始感受到成长的烦恼。有一次数学考试，我只考了70分，看着试卷上鲜红的分数，眼泪不争气地流了下来。回到家，我把自己关在房间里，不愿意见任何人。母亲轻轻推开门，坐在我身边，温柔地说："孩子，失败并不可怕，可怕的是失去再次尝试的勇气。"她的话像一束光，照亮了我心中的阴霾。从那以后，我学会了面对挫折，学会了在跌倒后重新站起来。

成长的过程中，我也学会了感恩。记得有一年冬天，父亲生病住院，母亲日夜守护在病床前，憔悴的面容让我心疼不已。那段时间，我每天放学后都会去医院帮忙，给父亲喂饭、擦身，陪他聊天。看着父母为我付出的一切，我突然意识到，自己已经不再是那个只会索取的孩子了。我开始懂得回报，懂得用自己的方式去爱他们。这种感悟，让我的心灵变得更加丰盈。

如今，站在青春的门槛上，我回望来时的路，那些曾经以为过不去的坎，都已经成为了成长的养分。我明白了，成长就是一个不断认识自我、完善自我的过程。它教会我们坚强，教会我们感恩，教会我们如何在这个复杂的世界中找到属于自己的位置。

未来的路还很长，我会继续前行，在成长的道路上留下更多坚实的足迹。无论遇到什么困难，我都会记住母亲的话：不要害怕失败，因为每一次跌倒，都是为了更好地站起来。成长的足迹，将伴随我走向更加美好的明天。"""
    
    print("🚀 开始评分...")
    print(f"题目：{essay_prompt.title}")
    print(f"字数：{len(essay_text)} 字")
    
    try:
        # 单篇评分
        result = await score_single_essay(essay_text, essay_prompt, config)
        
        # 打印报告
        print_report(result)
        
        # 保存结果
        output_file = Path(__file__).parent / "scoring_result.json"
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"\n✅ 评分结果已保存到：{output_file}")
        
    except Exception as e:
        print(f"\n❌ 评分失败：{str(e)}")
        import traceback
        traceback.print_exc()


async def batch_example():
    """批量评分示例"""
    
    config = load_config()
    
    essay_prompt = EssayPrompt(
        title="以'成长'为话题，写一篇不少于800字的作文",
        requirements="立意自定，文体不限（诗歌除外），题目自拟",
        word_limit=800
    )
    
    # 多篇作文
    essays = [
        {
            "student_id": "2024001",
            "student_name": "张三",
            "text": "作文内容1..."
        },
        {
            "student_id": "2024002",
            "student_name": "李四",
            "text": "作文内容2..."
        }
    ]
    
    print("🚀 开始批量评分...")
    results = await batch_score_essays(essays, essay_prompt, config)
    
    # 打印所有报告
    for result in results:
        print_report(result)
    
    # 保存批量结果
    output_file = Path(__file__).parent / "batch_scoring_results.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n✅ 批量评分结果已保存到：{output_file}")


async def handwriting_example(_input):
    """手写作文评分示例"""
    
    config = load_config()
    # data = {
    #         "img_list": inferlist,
    #         "additionalAnswers": request.additionalAnswers,
    #         "scoringScale": scoringScale,
    #         "ref_essay": request.referenceAnswer,
    #         "essay_type": essay_type,
    #         "pointVoList": request.pointVoList,
    #         "config_path": config_path,
    #         "output_dir": output_dir,
    #         "method": config["data_source"]["method"]
    #     }
    config['out_dir']['ocr_dir'] = os.path.join(_input["output_dir"],"ocr_dir")
    config['out_dir']['grade_dir'] = os.path.join(_input["output_dir"],"grade_dir")
    os.makedirs(config['out_dir']['ocr_dir'],exist_ok=True)
    os.makedirs(config['out_dir']['grade_dir'],exist_ok=True)
    config['method'] = _input["method"]
    config['agents']['content']['max_score'] = _input['pointVoList'][0]['pointScore']
    config['agents']['logic']['max_score'] = _input['pointVoList'][1]['pointScore']
    config['agents']['expression']['max_score'] = _input['pointVoList'][2]['pointScore']
    config['scoring']['total_score'] =float(_input['pointVoList'][0]['pointScore']) + float(_input['pointVoList'][1]['pointScore']) +  float(_input['pointVoList'][2]['pointScore'])
    config['target_word'] = _input['target_word']
    essay_images =  _input['img_list']
    essay_prompt = EssayPrompt(
        title=_input['additionalAnswers'],
        requirements="",
        word_limit=config['target_word']
    )
    
    # 手写作文图片路径（可以是单张或多张）
    # essay_image = "path/to/handwriting_essay.jpg"
    # 或者多页作文
    # essay_images = ["/data/weidu_new/code_25/0703/dfjg_chinese_rec_v1/Template/chinese_essay/test/33003000600025_00_2_9.png", "/data/weidu_new/code_25/0703/dfjg_chinese_rec_v1/Template/chinese_essay/test/33003000600025_00_2_10.png", "/data/weidu_new/code_25/0703/dfjg_chinese_rec_v1/Template/chinese_essay/test/33003000600025_00_2_11.png"]
    
    print("🚀 开始评分手写作文...")
    print(f"题目：{essay_prompt.title}")
    print(f"图片：{essay_images}")
    out_dir = config['out_dir']['grade_dir']
    output_file = os.path.join(out_dir,essay_images[0].split("/")[-1].rsplit('.',1)[0]+".json")
    result_final = {}
    if os.path.isfile(output_file):
        try:
            with open(output_file, "r") as f:
                result = json.load(f)
            result_final = {
                "ocr_text": result["ocr_result"]['recognized_text'],
                "grade_1": {
                    "total_score": result["final_score"],
                    "content_score": result["final_content_score"],
                    "structure_score": result["final_structure_score"],
                    "language_score": result["final_expression_score"],
                    "content_comment": result['detailed_reports']["content"]['comments'] ,     
                    "structure_comment":result['detailed_reports']["logic"]['comments'] ,                        
                    "language_comment": result['detailed_reports']["expression"]['comments'] ,     
                    "comment": result["final_comments"],                 
                    },
                "grade_2": {},
                "topic":_input['additionalAnswers'] ,
                "scoring_scale": _input['scoringScale'],
                "output_file": output_file,
                "pointVoList": _input['pointVoList']
            }
        except Exception as e:
            print(f"Warning: Failed to read or parse cache file ({output_file}): {e}. Calling API instead.")
        

    else:
        # pass
        # if 1==2:
        try:
            # 评分（会自动进行 OCR 识别）
            result = await score_single_essay(
                essay_image=essay_images,
                prompt=essay_prompt,
                config=config
            )
            
            # 打印报告
            print_report(result)
            
            # 显示识别的文本
            if 'ocr_result' in result:
                print("\n" + "="*60)
                print("📝 OCR 识别的文本")
                print("="*60)
                print(result['ocr_result']['recognized_text'])
                print(f"\n字数：{result['ocr_result']['word_count']} 字")
            
            # 保存结果

            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(result, f, ensure_ascii=False, indent=2)
            print(f"\n✅ 评分结果已保存到：{output_file}")
            result_final = {
                "ocr_text": result["ocr_result"]['recognized_text'],
                "grade_1": {
                    "total_score": result["final_score"],
                    "content_score": result["final_content_score"],
                    "structure_score": result["final_structure_score"],
                    "language_score": result["final_expression_score"],
                    "content_comment": result['detailed_reports']["content"]['comments'] ,     
                    "structure_comment":result['detailed_reports']["logic"]['comments'] ,                        
                    "language_comment": result['detailed_reports']["expression"]['comments'] ,     
                    "comment": result["final_comments"],                 
                    },
                "grade_2": {},
                "topic":_input['additionalAnswers'] ,
                "scoring_scale": _input['scoringScale'],
                "output_file": output_file,
                "pointVoList": _input['pointVoList']
            }
        except Exception as e:
            print(f"\n❌ 评分失败：{str(e)}")
            import traceback
            traceback.print_exc()
        

    return result_final


if __name__ == "__main__":
    # 运行单篇评分示例（文本作文）
    # asyncio.run(main())
    
    # 如果需要批量评分，取消下面的注释
    # asyncio.run(batch_example())
    
    # 如果需要评分手写作文，取消下面的注释
    asyncio.run(handwriting_example())

"""
下载中文语料数据

这个脚本提供多种中文语料的下载选项。

使用方法:
    python data/download_chinese.py --source wikipedia    # 下载维基百科
    python data/download_chinese.py --source classic      # 下载古典文学
    python data/download_chinese.py --source news         # 下载新闻数据
"""

import os
import sys
import urllib.request
import argparse
from pathlib import Path


def download_file(url: str, filepath: str, description: str = None) -> bool:
    """
    下载文件
    
    参数:
        url: 下载链接
        filepath: 保存路径
        description: 文件描述
    
    返回:
        是否成功
    """
    if description:
        print(f"正在下载: {description}")
    print(f"URL: {url}")
    print(f"保存到: {filepath}")
    
    try:
        # 添加用户代理避免被拒绝
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }
        req = urllib.request.Request(url, headers=headers)
        
        with urllib.request.urlopen(req, timeout=60) as response:
            with open(filepath, 'wb') as f:
                f.write(response.read())
        
        print(f"下载完成!")
        return True
    except Exception as e:
        print(f"下载失败: {e}")
        return False


def download_wikipedia(output_dir: str) -> str:
    """
    下载中文维基百科数据
    
    注意：维基百科dump文件很大（几GB），这里只提供链接信息
    实际使用需要手动下载并处理
    """
    print("\n" + "=" * 60)
    print("中文维基百科数据")
    print("=" * 60)
    
    print("""
维基百科数据需要手动下载，步骤如下：

1. 访问: https://dumps.wikimedia.org/zhwiki/latest/
2. 下载: zhwiki-latest-pages-articles.xml.bz2 (约2-3GB)
3. 使用WikiExtractor处理:
   pip install wikiextractor
   python -m wikiextractor.WikiExtractor zhwiki-latest-pages-articles.xml.bz2

或者使用预处理好的数据集：
- https://github.com/brightmart/nlp_chinese_corpus
- https://huggingface.co/datasets/wikipedia
""")
    
    return None


def download_classic(output_dir: str) -> str:
    """
    下载中国古典文学
    """
    print("\n" + "=" * 60)
    print("中国古典文学数据")
    print("=" * 60)
    
    # 创建输出目录
    raw_dir = os.path.join(output_dir, "raw")
    os.makedirs(raw_dir, exist_ok=True)
    
    # 古典文学数据源（GitHub镜像）
    sources = {
        "三体": "https://raw.githubusercontent.com/Endless-Learning/chain-of-thought-hub/main/data/santi.txt",
    }
    
    # 由于网络限制，我们创建一个示例文本
    sample_text = """
红楼梦

第一回 甄士隐梦幻识通灵 贾雨村风尘怀闺秀

此开卷第一回也。作者自云：因曾历过一番梦幻之后，故将真事隐去，而借"通灵"之说，撰此《石头记》一书也。故曰"甄士隐"云云。但书中所记何事何人？自又云："今风尘碌碌，一事无成，忽念及当日所有之女子，一一细考较去，觉其行止见识，皆出于我之上。何我堂堂须眉，诚不若彼裙钗哉？实愧则有余，悔又无益之大无可如何之日也！当此，则自欲将已往所赖天恩祖德，锦衣纨绔之时，饫甘餍肥之日，背父兄教育之恩，负师友规谈之德，以至今日一技无成，半生潦倒之罪，编述一集，以告天下人：我之罪固不免，然闺阁中本自历历有人，万不可因我之不肖，自护己短，一并使其泯灭也。虽今日之茅椽蓬牖，瓦灶绳床，其晨夕风露，阶柳庭花，亦未有妨我之襟怀笔墨者。虽我未学，下笔无文，又何妨用假语村言，敷演出一段故事来，亦可使闺阁昭传，复可悦世之目，破人愁闷，不亦宜乎？故曰'贾雨村'云云。"

此回中凡用"梦"用"幻"等字，是提醒阅者眼目，亦是此书立意本旨。

列位看官：你道此书从何而来？说起根由虽近荒唐，细按则深有趣味。待在下将此来历注明，方使阅者了然不惑。

原来女娲氏炼石补天之时，于大荒山无稽崖练成高经十二丈、方经二十四丈顽石三万六千五百零一块。娲皇氏只用了三万六千五百块，只单单剩了一块未用，便弃在此山青埂峰下。谁知此石自经煅炼之后，灵性已通，因见众石俱得补天，独自己无材不堪入选，遂自怨自叹，日夜悲号惭愧。

一日，正当嗟悼之际，俄见一僧一道远远而来，生得骨格不凡，丰神迥异，说说笑笑来至峰下，坐于石边高谈快论。先是说些云山雾海神仙玄幻之词，后便说到红尘中荣华富贵。此石听了，不觉打动凡心，也想要到人间去享一享这荣华富贵，但自恨粗蠢，不得已，便口吐人言，向那僧道说道："大师，弟子蠢物，不能见礼了。适闻二位谈那人世间荣耀繁华，心切慕之。弟子质虽粗蠢，性却稍通，况见二仙形仙迹，高人恳请携带弟子得入红尘，在那富贵场中、温柔乡里受享几年，自当永佩洪恩，万劫不忘也。"

三国演义

第一回 宴桃园豪杰三结义 斩黄巾英雄首立功

话说天下大势，分久必合，合久必分。周末七国分争，并入于秦。及秦灭之后，楚、汉分争，又并入于汉。汉朝自高祖斩白蛇而起义，一统天下，后来光武中兴，传至献帝，遂分为三国。推其致乱之由，殆始于桓、灵二帝。桓帝禁锢善类，崇信宦官。及桓帝崩，灵帝即位，大将军窦武、太傅陈蕃共相辅佐。时有宦官曹节等弄权，窦武、陈蕃谋诛之，机事不密，反为所害，中涓自此愈横。

建宁二年四月望日，帝御温德殿。方升座，殿角狂风骤起。只见一条大青蛇，从梁上飞将下来，蟠于椅上。帝惊倒，左右急救入宫，百官俱奔避。须臾，蛇不见了。忽然大雷大雨，加以冰雹，落到半夜方止，坏却房屋无数。建宁四年二月，洛阳地震；又海水泛溢，沿海居民，尽被大浪卷入海中。光和元年，雌鸡化雄。六月朔，黑气十余丈，飞入温德殿中。秋七月，有虹现于玉堂；五原山岸，尽皆崩裂。种种不祥，非止一端。

西游记

第一回 灵根育孕源流出 心性修持大道生

诗曰：
混沌未分天地乱，茫茫渺渺无人见。
自从盘古破鸿蒙，开辟从兹清浊辨。
覆载群生仰至仁，发明万物皆成善。
欲知造化会元功，须看西游释厄传。

盖闻天地之数，有十二万九千六百岁为一元。将一元分为十二会，乃子、丑、寅、卯、辰、巳、午、未、申、酉、戌、亥之十二支也。每会该一万八百岁。且就一日而论：子时得阳气，而丑则鸡鸣；寅不通光，而卯则日出；辰时食后，而巳则挨排；日午天中，而未则西蹉；申时晡而日落酉，戌黄昏而人定亥。譬于大数，若到戌会之终，则天地昏蒙而万物否矣。再去五千四百岁，交亥会之初，则当黑暗，而两间人物俱无矣，故曰混沌。又五千四百岁，亥会将终，贞下起元，近子之会，而复逐渐开明。邵康节曰："冬至子之半，天心无改移。一阳初动处，万物未生时。"到此天始有根。再五千四百岁，正当子会，轻清上腾，有日有月有星有辰。日月星辰，谓之四象。故曰天开于子。又经五千四百岁，子会将终，近丑之会，而逐渐坚实。易曰："大哉乾元！至哉坤元！万物资生，乃顺承天。"至此，地始凝结。再五千四百岁，正当丑会，重浊下凝，有水有火有山有石有土。水火山石土，谓之五形。故曰地辟于丑。又经五千四百岁，丑会终而寅会之初，发生万物。历曰："天气下降，地气上升；天地交合，群物皆生。"至此，天清地爽，阴阳交合。再五千四百岁，正当寅会，生人生兽生禽，正谓天地人，三才定位。故曰人生于寅。

水浒传

第一回 张天师祈禳瘟疫 洪太尉误走妖魔

话说大宋仁宗天子在位，嘉祐三年三月三日五更三点，天子驾坐紫宸殿，受百官朝贺。礼毕，因众官拜伏于地，只见那班部中闪出一员大臣，越班启奏。天子看时，乃是参知政事范仲淹。帝问曰："卿有何事？"仲淹曰："目今天灾盛行，军民涂炭，日久不能安。臣愚，伏望陛下释罪宽恩，以禳天灾，救济万民。"天子曰："何人可往？"仲淹曰："臣举一人，乃是江西信州龙虎山嗣汉天师，道法无边，可以此人前往禳灾。"天子准奏，令翰林院草诏，命范仲淹为天使，前往江西龙虎山，宣请嗣汉天师星夜来朝，祈禳瘟疫。

"""* 50  # 重复50次以增加数据量
    
    filepath = os.path.join(raw_dir, "chinese_classic.txt")
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(sample_text)
    
    print(f"\n示例中文语料已创建: {filepath}")
    print(f"文件大小: {len(sample_text):,} 字符")
    
    return filepath


def download_news(output_dir: str) -> str:
    """
    下载新闻数据
    
    注意：这里只提供信息，实际需要手动下载
    """
    print("\n" + "=" * 60)
    print("中文新闻数据")
    print("=" * 60)
    
    print("""
推荐使用以下公开新闻数据集：

1. 搜狐新闻数据集
   - https://www.sogou.com/labs/resource/cs.php

2. 今日头条新闻数据集
   - https://github.com/aceimnorstuvwxz/toutiao-text-classfication-dataset

3. 中文新闻分类数据集
   - https://github.com/ChristyHKL/Chinese_News_Classification

下载后请将文本文件放到 data/raw/ 目录下。
""")
    
    return None


def main():
    parser = argparse.ArgumentParser(description="下载中文语料数据")
    parser.add_argument(
        "--source",
        type=str,
        default="classic",
        choices=["wikipedia", "classic", "news", "all"],
        help="数据源类型"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="输出目录"
    )
    
    args = parser.parse_args()
    
    # 确定输出目录
    if args.output:
        output_dir = args.output
    else:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        output_dir = os.path.dirname(script_dir)  # 项目根目录
    
    print("=" * 60)
    print("Nano-GPT 中文语料下载")
    print("=" * 60)
    
    if args.source in ["classic", "all"]:
        filepath = download_classic(output_dir)
        if filepath:
            print(f"\n可以使用以下命令处理数据:")
            print(f"python data/prepare_data.py --input {filepath}")
    
    if args.source in ["wikipedia", "all"]:
        download_wikipedia(output_dir)
    
    if args.source in ["news", "all"]:
        download_news(output_dir)
    
    print("\n" + "=" * 60)
    print("下载完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()

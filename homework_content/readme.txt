信息检索作业代码（功能）使用说明:
一：代码使用说明：
1.该项目的主要代码文件为 information_search_learn3_4.py
2.该项目实现的过程中一共出现过四代代码，而第四代代码即为最终版本的python代码
3.运行该代码只需在电脑本地终端中cd进入项目文件（文本训练集与代码在同一文件夹）
后再分别使用index-dir，search等命令实现具体内容的检索

二：功能说明:
1.打开文件在电脑终端可通过命令python3 information_search_learn3_4.py index-dir uploads/
实现文本数据集倒排索引的功能，索引结果可在项目文件夹中查看json文件，且索引结果固定之后不再改变（除非用户主动使用命令行更改）。
2.实现倒排索引功能之后，即可通过python3 information_search_learn3_4.py search (+ content)命令来实现内容查找功能。
3.还可以使用命令：python3 information_search_learn3_4.py reset命令来实现清除已索引内容的功能。

三：具体表现请看文件夹中所附的图片
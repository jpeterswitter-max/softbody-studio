# 试用反馈 · Feedback

最有用的反馈是一项具体任务和第一个遇到的阻碍。可以用中文或英文提交 Issue。一次只描述一个问题，方便复现和跟踪。

1. 你想模拟什么？当时需要做什么决定？
2. 从哪个预设开始，修改了什么？期望值和实际值分别是多少？请标明单位及对照依据。
3. 如果只能改进一件事，什么会让你愿意再次使用？

“反馈摘要”只记录上一次完整工况。若问题发生在导入、取消或失败时，请另写失败步骤和报错。请先删除敏感参数。无需提供客户资料、私有网格、完整 JSON 或真实生产数据。

Open an Issue with the task, steps, expected and actual behavior, units and the first blocker. Include your OS and browser or toolchain. The local Markdown summary covers the last **completed** run only. Describe failed attempts separately. Redact sensitive parameters and use a minimal synthetic example.

For patches, explain the physical assumption being changed, add a regression test and run the relevant [checks](README.md#native-examples-and-validation). Include both step sizes when changing contact behavior.

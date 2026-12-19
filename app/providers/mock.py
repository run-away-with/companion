from app.contracts import ModelRequest, ModelResult


class MockProvider:
    def generate(self, request: ModelRequest) -> ModelResult:
        replies = {
            "listen": "我在听。你愿意的话，可以按自己的节奏继续说。",
            "reflect": "我们可以先捋一捋。你想从发生的事情说起，还是先说此刻的感受？",
            "next_step": "我们可以一起想一个小步骤。眼下哪件事是你最想先处理的？",
        }
        return ModelResult(replies[request.strategy])

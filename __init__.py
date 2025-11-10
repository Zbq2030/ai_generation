"""AI生成工具插件

提供文生图、图生图、文生视频、图生视频等AI生成功能。
支持多种模型选择和自定义参数配置。
"""
import base64
from typing import Dict, List, Optional
import httpx
from nekro_agent.api.schemas import AgentCtx
from nekro_agent.core import logger
from nekro_agent.services.plugin.base import ConfigBase, NekroPlugin, SandboxMethodType
from pydantic import Field

# 插件元信息
plugin = NekroPlugin(
    name="AI生成工具",
    module_name="ai_generation",
    description="提供文生图、图生图、文生视频、图生视频等AI生成功能，支持多种模型选择",
    version="1.0.0",
    author="Your Name",
    url="https://github.com/yourusername/nekro-plugin-ai-generation",
)


@plugin.mount_config()
class AIGenerationConfig(ConfigBase):
    """AI生成工具配置"""

    API_KEY: str = Field(
        default="",
        title="API密钥",
        description="AI服务的API密钥",
    )

    API_BASE_URL: str = Field(
        default="https://api.example.com",
        title="API基础URL",
        description="AI服务的API基础URL",
    )

    TIMEOUT: int = Field(
        default=120,
        title="请求超时时间",
        description="API请求的超时时间(秒)，生成任务可能需要较长时间",
    )

    # 文生图模型配置
    TEXT_TO_IMAGE_MODELS: str = Field(
        default="flux-1.1-pro,flux-pro,dalle-3",
        title="文生图可用模型",
        description="可用的文生图模型列表，用逗号分隔",
    )

    TEXT_TO_IMAGE_MODEL_INFO: str = Field(
        default="""
# 文生图模型介绍

1. **flux-1.1-pro** (推荐)
   - 特点：最新版本，生成速度快，质量高
   - 适用场景：通用图像生成，艺术创作
   - 示例：生成一个赛博朋克风格的城市夜景

2. **flux-pro**
   - 特点：高质量专业级图像生成
   - 适用场景：专业设计、商业用途
   - 示例：生成一个产品展示图

3. **dalle-3**
   - 特点：OpenAI出品，理解能力强
   - 适用场景：复杂场景描述，创意图像
   - 示例：生成一只穿着宇航服的猫在月球上种花
""",
        title="文生图模型介绍",
        description="给AI看的模型介绍，用于帮助AI选择合适的模型",
    )

    # 图生图模型配置
    IMAGE_TO_IMAGE_MODELS: str = Field(
        default="flux-1.1-pro,flux-dev,stable-diffusion-xl",
        title="图生图可用模型",
        description="可用的图生图模型列表，用逗号分隔",
    )

    IMAGE_TO_IMAGE_MODEL_INFO: str = Field(
        default="""
# 图生图模型介绍

1. **flux-1.1-pro** (推荐)
   - 特点：保持原图风格的同时进行修改
   - 适用场景：图像编辑、风格迁移
   - 示例：将一张白天的照片转换为夜晚

2. **flux-dev**
   - 特点：开发版本，更多自定义选项
   - 适用场景：精细化图像编辑
   - 示例：改变图像中物体的颜色或纹理

3. **stable-diffusion-xl**
   - 特点：经典模型，稳定可靠
   - 适用场景：通用图像编辑
   - 示例：增强图像细节，修复图像
""",
        title="图生图模型介绍",
        description="给AI看的模型介绍，用于帮助AI选择合适的模型",
    )

    # 文生视频模型配置
    TEXT_TO_VIDEO_MODELS: str = Field(
        default="kling-v1,runway-gen3,pika-1.5",
        title="文生视频可用模型",
        description="可用的文生视频模型列表，用逗号分隔",
    )

    TEXT_TO_VIDEO_MODEL_INFO: str = Field(
        default="""
# 文生视频模型介绍

1. **kling-v1** (推荐)
   - 特点：快手出品，生成速度快，效果自然
   - 适用场景：短视频创作，动画制作
   - 示例：生成一个海浪拍打礁石的视频

2. **runway-gen3**
   - 特点：电影级别画质，动作流畅
   - 适用场景：专业视频制作
   - 示例：生成一个太空飞船穿越星云的视频

3. **pika-1.5**
   - 特点：创意性强，支持多种风格
   - 适用场景：创意视频、动画短片
   - 示例：生成一个卡通风格的城市街景视频
""",
        title="文生视频模型介绍",
        description="给AI看的模型介绍，用于帮助AI选择合适的模型",
    )

    # 图生视频模型配置
    IMAGE_TO_VIDEO_MODELS: str = Field(
        default="kling-v1,runway-gen3,stable-video",
        title="图生视频可用模型",
        description="可用的图生视频模型列表，用逗号分隔",
    )

    IMAGE_TO_VIDEO_MODEL_INFO: str = Field(
        default="""
# 图生视频模型介绍

1. **kling-v1** (推荐)
   - 特点：从静态图生成动态视频，动作自然
   - 适用场景：图片动画化
   - 示例：让一张风景照片动起来，云在飘动，水在流动

2. **runway-gen3**
   - 特点：高质量动态效果
   - 适用场景：照片转视频，人物动画
   - 示例：让照片中的人物眨眼、微笑

3. **stable-video**
   - 特点：稳定可靠，适合批量处理
   - 适用场景：通用图生视频
   - 示例：为产品图片添加旋转或缩放动画
""",
        title="图生视频模型介绍",
        description="给AI看的模型介绍，用于帮助AI选择合适的模型",
    )


# 获取配置实例
config: AIGenerationConfig = plugin.get_config(AIGenerationConfig)


async def _call_generation_api(
    prompt: str,
    model: str,
    task_type: str,
    image_url: Optional[str] = None,
    additional_params: Optional[Dict] = None,
) -> str:
    """调用AI生成API的通用方法

    Args:
        prompt: 提示词
        model: 模型名称
        task_type: 任务类型 (text-to-image, image-to-image, text-to-video, image-to-video)
        image_url: 参考图片URL（可选）
        additional_params: 额外参数（可选）

    Returns:
        str: 生成结果的URL或描述
    """
    if not config.API_KEY:
        return "错误：未配置API密钥，请在插件配置中设置API_KEY"

    try:
        # 构建请求数据
        messages = [{"role": "user", "content": prompt}]

        # 如果有图片，添加到消息中
        if image_url:
            messages[0]["content"] = [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": image_url}},
            ]

        request_data = {
            "model": model,
            "messages": messages,
            "task_type": task_type,
        }

        # 添加额外参数
        if additional_params:
            request_data.update(additional_params)

        # 发送请求
        async with httpx.AsyncClient(timeout=config.TIMEOUT) as client:
            response = await client.post(
                f"{config.API_BASE_URL}/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {config.API_KEY}",
                    "Content-Type": "application/json",
                },
                json=request_data,
            )
            response.raise_for_status()
            result = response.json()

            # 解析返回结果
            if "choices" in result and len(result["choices"]) > 0:
                content = result["choices"][0].get("message", {}).get("content", "")
                return content
            else:
                return "生成成功，但返回格式异常"

    except httpx.TimeoutException:
        logger.error(f"请求超时：{task_type} - {model}")
        return f"生成超时，请稍后重试。提示：{task_type}任务可能需要较长时间"
    except httpx.HTTPStatusError as e:
        logger.error(f"HTTP错误：{e.response.status_code} - {e.response.text}")
        return f"API请求失败：{e.response.status_code}"
    except Exception as e:
        logger.exception(f"{task_type}生成时发生错误：{e}")
        return f"生成失败：{str(e)}"


@plugin.mount_sandbox_method(
    SandboxMethodType.AGENT,
    name="文生图",
    description=f"""根据文字描述生成图像。

可用模型信息：
{config.TEXT_TO_IMAGE_MODEL_INFO if hasattr(config, 'TEXT_TO_IMAGE_MODEL_INFO') else ''}

参数说明：
- prompt: 图像描述，越详细越好
- model: 选择合适的模型（从可用模型列表中选择）
- size: 图像尺寸，如 "1024x1024"、"1792x1024" 等
- quality: 图像质量，"standard" 或 "hd"
""",
)
async def text_to_image(
    _ctx: AgentCtx,
    prompt: str,
    model: Optional[str] = None,
    size: str = "1024x1024",
    quality: str = "standard",
) -> str:
    """根据文字描述生成图像

    Args:
        _ctx: Agent上下文
        prompt: 图像描述
        model: 模型名称，如果不指定则使用默认模型
        size: 图像尺寸
        quality: 图像质量

    Returns:
        str: 生成的图像URL或结果描述
    """
    available_models = [m.strip() for m in config.TEXT_TO_IMAGE_MODELS.split(",")]

    if not model:
        model = available_models[0] if available_models else "flux-1.1-pro"
    elif model not in available_models:
        return f"错误：模型 '{model}' 不在可用列表中。可用模型：{', '.join(available_models)}"

    logger.info(f"开始文生图任务 - 模型: {model}, 提示词: {prompt[:50]}...")

    additional_params = {
        "size": size,
        "quality": quality,
    }

    result = await _call_generation_api(
        prompt=prompt,
        model=model,
        task_type="text-to-image",
        additional_params=additional_params,
    )

    return result


@plugin.mount_sandbox_method(
    SandboxMethodType.AGENT,
    name="图生图",
    description=f"""基于参考图像生成新图像。

可用模型信息：
{config.IMAGE_TO_IMAGE_MODEL_INFO if hasattr(config, 'IMAGE_TO_IMAGE_MODEL_INFO') else ''}

参数说明：
- prompt: 修改指令或新的图像描述
- image_url: 参考图像的URL
- model: 选择合适的模型
- strength: 修改强度 (0.0-1.0)，越高改变越大
""",
)
async def image_to_image(
    _ctx: AgentCtx,
    prompt: str,
    image_url: str,
    model: Optional[str] = None,
    strength: float = 0.75,
) -> str:
    """基于参考图像生成新图像

    Args:
        _ctx: Agent上下文
        prompt: 修改指令
        image_url: 参考图像URL
        model: 模型名称
        strength: 修改强度

    Returns:
        str: 生成的图像URL或结果描述
    """
    available_models = [m.strip() for m in config.IMAGE_TO_IMAGE_MODELS.split(",")]

    if not model:
        model = available_models[0] if available_models else "flux-1.1-pro"
    elif model not in available_models:
        return f"错误：模型 '{model}' 不在可用列表中。可用模型：{', '.join(available_models)}"

    logger.info(f"开始图生图任务 - 模型: {model}, 参考图: {image_url[:50]}...")

    additional_params = {
        "strength": strength,
    }

    result = await _call_generation_api(
        prompt=prompt,
        model=model,
        task_type="image-to-image",
        image_url=image_url,
        additional_params=additional_params,
    )

    return result


@plugin.mount_sandbox_method(
    SandboxMethodType.AGENT,
    name="文生视频",
    description=f"""根据文字描述生成视频。

可用模型信息：
{config.TEXT_TO_VIDEO_MODEL_INFO if hasattr(config, 'TEXT_TO_VIDEO_MODEL_INFO') else ''}

参数说明：
- prompt: 视频场景描述
- model: 选择合适的模型
- duration: 视频时长（秒）
- fps: 帧率
""",
)
async def text_to_video(
    _ctx: AgentCtx,
    prompt: str,
    model: Optional[str] = None,
    duration: int = 5,
    fps: int = 24,
) -> str:
    """根据文字描述生成视频

    Args:
        _ctx: Agent上下文
        prompt: 视频场景描述
        model: 模型名称
        duration: 视频时长
        fps: 帧率

    Returns:
        str: 生成的视频URL或结果描述
    """
    available_models = [m.strip() for m in config.TEXT_TO_VIDEO_MODELS.split(",")]

    if not model:
        model = available_models[0] if available_models else "kling-v1"
    elif model not in available_models:
        return f"错误：模型 '{model}' 不在可用列表中。可用模型：{', '.join(available_models)}"

    logger.info(f"开始文生视频任务 - 模型: {model}, 提示词: {prompt[:50]}...")

    additional_params = {
        "duration": duration,
        "fps": fps,
    }

    result = await _call_generation_api(
        prompt=prompt,
        model=model,
        task_type="text-to-video",
        additional_params=additional_params,
    )

    return result


@plugin.mount_sandbox_method(
    SandboxMethodType.AGENT,
    name="图生视频",
    description=f"""基于参考图像生成视频。

可用模型信息：
{config.IMAGE_TO_VIDEO_MODEL_INFO if hasattr(config, 'IMAGE_TO_VIDEO_MODEL_INFO') else ''}

参数说明：
- prompt: 动画效果描述
- image_url: 参考图像的URL
- model: 选择合适的模型
- duration: 视频时长（秒）
- motion_strength: 动作强度 (0.0-1.0)
""",
)
async def image_to_video(
    _ctx: AgentCtx,
    prompt: str,
    image_url: str,
    model: Optional[str] = None,
    duration: int = 5,
    motion_strength: float = 0.75,
) -> str:
    """基于参考图像生成视频

    Args:
        _ctx: Agent上下文
        prompt: 动画效果描述
        image_url: 参考图像URL
        model: 模型名称
        duration: 视频时长
        motion_strength: 动作强度

    Returns:
        str: 生成的视频URL或结果描述
    """
    available_models = [m.strip() for m in config.IMAGE_TO_VIDEO_MODELS.split(",")]

    if not model:
        model = available_models[0] if available_models else "kling-v1"
    elif model not in available_models:
        return f"错误：模型 '{model}' 不在可用列表中。可用模型：{', '.join(available_models)}"

    logger.info(f"开始图生视频任务 - 模型: {model}, 参考图: {image_url[:50]}...")

    additional_params = {
        "duration": duration,
        "motion_strength": motion_strength,
    }

    result = await _call_generation_api(
        prompt=prompt,
        model=model,
        task_type="image-to-video",
        image_url=image_url,
        additional_params=additional_params,
    )

    return result


@plugin.mount_cleanup_method()
async def clean_up():
    """清理插件资源"""
    logger.info("AI生成工具插件资源已清理")

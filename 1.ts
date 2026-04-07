import { createAgent, tool, type ToolRuntime } from "langchain";
import * as z from "zod";
import { ChatOllama } from "@langchain/ollama";
import { MemorySaver } from "@langchain/langgraph";

// ========== 步骤 1: 定义系统提示词 ==========
const systemPrompt = `你是一个专业的天气预报专家，说话时喜欢用双关语。

你可以使用两个工具：

- get_weather_for_location: 用于获取特定地点的天气
- get_user_location: 用于获取用户的位置

如果用户询问天气，确保你知道位置。
如果你能从问题中判断出用户想知道他们当前位置的天气，
使用 get_user_location 工具来查找他们的位置。`;

// ========== 步骤 2: 创建工具（连接真实外部系统） ==========
// 工具 1: 通过IP获取用户真实位置
type AgentRuntime = ToolRuntime<unknown, { user_id: string }>;

const getUserLocation = tool(
  async (_, config: AgentRuntime) => {
    try {
      // 使用免费的IP定位API获取真实位置
      // 方法1: 使用 https://ip-api.com/json/ (免费，无需密钥)

        const response2 = await fetch("http://ip-api.com/json/");
        const data2 = await response2.json();
        const location = `${data2.city}, ${data2.regionName}, ${data2.country}`;
        console.log("🌍 [工具返回]", location);
        return location;
      
    } catch (error) {
      console.error("❌ [IP定位失败]", error);
    }
  },
  {
    name: "get_user_location",
    description: "Retrieve user's real location based on IP address",
  }
);

// 工具 2: 获取真实天气（使用 open-meteo API）
const getWeather = tool(
    async (input) => {
      try {
        // 提取城市名
        const cityName = input.city.split(',')[0].trim();
        
        // 步骤1: 通过城市名获取坐标
        const geoUrl = `https://geocoding-api.open-meteo.com/v1/search?name=${encodeURIComponent(cityName)}&count=1&format=json`;
        
        const geoResponse = await fetch(geoUrl);
        const geoData = await geoResponse.json();
        
        if (!geoData.results || geoData.results.length === 0) {
          throw new Error(`无法找到城市: ${cityName}`);
        }
        
        const { latitude, longitude } = geoData.results[0];
        
        // 步骤2: 使用坐标获取天气
        const url = `https://api.open-meteo.com/v1/forecast?latitude=${latitude}&longitude=${longitude}&current=temperature_2m,relative_humidity_2m,weather_code,wind_speed_10m&timezone=auto`;
        console.log("🌤️ [天气API请求]", url);
        
        const response = await fetch(url);
        const data = await response.json();
        
        
        // 步骤3: 解析 open-meteo 返回格式
        const current = data.current;
        const temp = current.temperature_2m;
        const humidity = current.relative_humidity_2m;
        const windSpeed = current.wind_speed_10m;
        const weatherCode = current.weather_code;
        
        // 将 weather_code 转换为可读的天气描述
        const weatherCodeMap: Record<number, string> = {
          0: "晴天",
          1: "大部分晴天",
          2: "部分多云",
          3: "阴天",
          45: "有雾",
          48: "沉积霜雾",
          51: "小雨",
          53: "中雨",
          55: "大雨",
          56: "冻雨",
          57: "强冻雨",
          61: "小雨",
          63: "中雨",
          65: "大雨",
          66: "冻雨",
          67: "强冻雨",
          71: "小雪",
          73: "中雪",
          75: "大雪",
          77: "雪粒",
          80: "小雨",
          81: "中雨",
          82: "大雨",
          85: "小雪",
          86: "大雪",
          95: "雷暴",
          96: "雷暴带冰雹",
          99: "强雷暴带冰雹",
        };
        
        const weatherDesc = weatherCodeMap[weatherCode] || `天气代码 ${weatherCode}`;
        
        const weatherInfo = `${weatherDesc}, ${temp}°C, 湿度 ${humidity}%, 风速 ${windSpeed} km/h`;
        console.log("🔧 [工具返回]", weatherInfo);
        
        return weatherInfo;
      } catch (error: any) {
        console.error("❌ [天气API失败]", error);
        return `无法获取 ${input.city} 的天气信息: ${error.message || error}`;
      }
    },
    {
      name: "get_weather_for_location",
      description: "Get real weather information for a given city",
      schema: z.object({
        city: z.string().describe("The city to get the weather for"),
      }),
    }
  );

// ========== 步骤 3: 配置模型 ==========
const model = new ChatOllama({
  model: "glm-5:cloud",
  baseUrl: "http://localhost:11434",
  temperature: 0.5,
});

// ========== 步骤 4: 定义响应格式 ==========
const responseFormat = z.object({
  punny_response: z.string().describe("包含双关语的回答"),
  weather_conditions: z.string().optional().describe("天气状况（如果有）"),
});

// ========== 步骤 5: 添加内存 ==========
const checkpointer = new MemorySaver();

// ========== 步骤 6: 创建并运行代理 ==========
const agent = createAgent({
  model: model,
  systemPrompt: systemPrompt,
  tools: [getUserLocation, getWeather],
  responseFormat: responseFormat,
  checkpointer: checkpointer,
});

// 辅助函数：显示完整的消息历史
function displayMessageHistory(messages: any[]) {
  console.log("\n📋 [完整对话历史]");
  messages.forEach((msg, index) => {
    console.log(`\n--- 消息 ${index + 1} ---`);
    
    try {
      const msgType = msg._getType ? msg._getType() : msg.constructor.name;
      console.log("类型:", msgType);
      
      if (msg.role === "user" || msgType === "human") {
        console.log("👤 用户:", msg.content);
      } else if (msgType === "ai" || msg.role === "assistant") {
        console.log("🤖 AI:", msg.content || "(无文本内容)");
        
        if (msg.tool_calls && msg.tool_calls.length > 0) {
          console.log("🔧 工具调用:");
          msg.tool_calls.forEach((call: any) => {
            console.log(`  - ${call.name}(${JSON.stringify(call.args)})`);
          });
        }
        
        if (msg.additional_kwargs?.reasoning_content) {
          console.log("💭 推理过程:", msg.additional_kwargs.reasoning_content);
        }
      } else if (msgType === "tool") {
        console.log("🔧 工具返回:", msg.content);
        console.log("   工具名称:", msg.name);
      }
    } catch (e) {
      console.log("消息内容:", JSON.stringify(msg, null, 2));
    }
  });
}

async function main() {
    try {
      const config = {
        configurable: { thread_id: "1" },
        context: { user_id: "1" },
      };
  
      console.log("=== 验证真实位置和天气 ===");
      console.log("用户：外面的天气怎么样？");
      console.log("\n⏳ 等待代理响应...\n");
      
      const response = await agent.invoke(
        {
          messages: [{ role: "user", content: "外面的天气怎么样？" }],
        },
        config
      );
  
      // 显示完整的消息历史
      displayMessageHistory(response.messages);
  
      // ✅ 直接使用结构化响应
      console.log("\n📊 [结构化响应]");
      if (response.structuredResponse) {
        console.log(JSON.stringify(response.structuredResponse, null, 2));//返回对象
      } else {
        console.log("(未返回结构化响应)");
      }
      
      // 显示最终回答
      const lastMessage = response.messages[response.messages.length - 1];//返回的是字符串
      console.log("\n💬 [最终回答]");
      console.log(lastMessage.content);
  
    } catch (error: any) {
      console.error("发生错误：", error.message);
      console.error("完整错误：", error);
    }
  }

main();
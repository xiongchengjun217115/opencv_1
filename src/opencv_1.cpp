#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <algorithm>

// Sobel 边缘检测
cv::Mat 计算行梯度(const cv::Mat &侧边图像)
{
    cv::Mat 平滑图像, 梯度, 行平均值;
    cv::GaussianBlur(侧边图像.clone(), 平滑图像, cv::Size(5, 5), 0);
    cv::Sobel(平滑图像, 梯度, CV_32F, 0, 1, 3);
    cv::reduce(cv::abs(梯度), 行平均值, 1, cv::REDUCE_AVG, CV_32F);
    return 行平均值;
}

// 分水岭算法
void 去除倒影(cv::Mat &灰度图, cv::Mat &HSV图, cv::Mat &mask,
                  cv::Rect 外接矩形, cv::Mat &调试图, int 地面线位置, double 梯度峰值,
                  int 地面梯度阈值, int 主体种子百分比, int 倒影种子百分比)
{
    int 图像高度 = mask.rows;
    int 主体结束位置 = 图像高度 * 主体种子百分比 / 100;
    int 倒影开始位置 = 图像高度 * 倒影种子百分比 / 100;
    bool 全身镜头 = 梯度峰值 >= 地面梯度阈值 && 外接矩形.y + 外接矩形.height > 主体结束位置 && 地面线位置 < 主体结束位置;
    cv::putText(调试图, cv::format("floor %.1f | %s", 梯度峰值, 全身镜头 ? "wide" : "close-up"),
                cv::Point(12, 40), cv::FONT_HERSHEY_SIMPLEX, 0.8,
                cv::Scalar(0, 255, 255), 2);
    if (!全身镜头) return;

    // 分水岭标记：1 背景，2 主体，3 倒影，0 未知。
    int 区域上边界 = 主体结束位置 - 8;
    int 起始行 = 主体结束位置 - 区域上边界;
    int 结束行 = 倒影开始位置 - 区域上边界;
    cv::Mat 分水岭区域 = mask.rowRange(区域上边界, 图像高度);
    cv::Mat 种子标记(分水岭区域.size(), CV_32SC1, cv::Scalar(1));
    种子标记.setTo(0, 分水岭区域);
    种子标记.rowRange(0, 起始行).setTo(2, 分水岭区域.rowRange(0, 起始行));
    种子标记.rowRange(结束行, 分水岭区域.rows).setTo(3, 分水岭区域.rowRange(结束行, 分水岭区域.rows));
    if (!cv::countNonZero(种子标记 == 2) || !cv::countNonZero(种子标记 == 3)) return;

    cv::Mat 调试区域 = 调试图.rowRange(区域上边界, 图像高度);
    调试区域.setTo(cv::Scalar(0, 200, 0), 种子标记 == 2);
    调试区域.setTo(cv::Scalar(255, 80, 0), 种子标记 == 3);

    // S、V、灰度
    cv::Mat S图, V图, 特征图;
    cv::extractChannel(HSV图, S图, 1);
    cv::extractChannel(HSV图, V图, 2);
    std::vector<cv::Mat> 通道数组 = {
        S图.rowRange(区域上边界, 图像高度), V图.rowRange(区域上边界, 图像高度), 灰度图.rowRange(区域上边界, 图像高度)
    };
    cv::merge(通道数组, 特征图);
    cv::GaussianBlur(特征图, 特征图, cv::Size(3, 3), 0);
    cv::watershed(特征图, 种子标记);

    cv::Mat 分割边界;
    cv::bitwise_and(种子标记 == -1, 分水岭区域, 分割边界);
    mask.rowRange(主体结束位置, 图像高度).setTo(0, 种子标记.rowRange(起始行, 种子标记.rows) != 2);
    调试区域.setTo(cv::Scalar(0, 0, 255), 分割边界);
}

// 稠密光流
void 光流去字幕(const cv::Mat &当前帧, const cv::Mat &历史帧,
                          cv::Mat &mask, double 静止阈值)
{
    int 图像高度 = 当前帧.rows, 图像宽度 = 当前帧.cols;
    int 上边界 = int(图像高度 * 0.80), 下边界 = int(图像高度 * 0.96), 右边界 = int(图像宽度 * 0.30);
    int 扩展上边界 = std::max(0, 上边界 - 40);
    int 扩展下边界 = std::min(图像高度, 下边界 + 40);
    int 扩展右边界 = std::min(图像宽度, 右边界 + 60);
    cv::Rect 字幕区域(0, 上边界, 右边界, 下边界 - 上边界);
    cv::Rect 扩展区域(0, 扩展上边界, 扩展右边界, 扩展下边界 - 扩展上边界);
    cv::Mat 当前灰度图, 历史灰度图, 光流;
    cv::cvtColor(当前帧(扩展区域), 当前灰度图, cv::COLOR_BGR2GRAY);
    cv::cvtColor(历史帧(扩展区域), 历史灰度图, cv::COLOR_BGR2GRAY);
    // 计算光流
    cv::calcOpticalFlowFarneback(当前灰度图, 历史灰度图, 光流,
                               0.5, 3, 15, 3, 5, 1.2, 0);//pdf默认参数
    std::vector<cv::Mat> 光流分量;
    cv::split(光流, 光流分量);
    cv::Mat 运动幅度图;
    cv::magnitude(光流分量[0], 光流分量[1], 运动幅度图);
    cv::Mat 局部运动幅度 = 运动幅度图(cv::Rect(0, 上边界 - 扩展上边界, 右边界, 下边界 - 上边界));

    // 开运算去除凸起
    cv::Mat 开运算结果, 候选凸起;
    cv::morphologyEx(mask, 开运算结果, cv::MORPH_OPEN,
                    cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 31)));
    cv::subtract(mask(字幕区域), 开运算结果(字幕区域), 候选凸起);
    cv::Mat 运动区域 = 局部运动幅度 > 2.0;
    cv::dilate(运动区域, 运动区域,
               cv::getStructuringElement(cv::MORPH_RECT, cv::Size(41, 41)));
    cv::Mat 静止区域 = 局部运动幅度 < 静止阈值;
    cv::Mat 删除区域;
    cv::bitwise_and(候选凸起, 静止区域, 删除区域);
    cv::bitwise_and(删除区域, 运动区域, 删除区域);
    cv::Mat 待处理区域 = mask(字幕区域);
    待处理区域.setTo(0, 删除区域);
}

// 头部和地面分块处理
void 分块修补(const cv::Mat &当前帧, const cv::Mat &HSV图, cv::Mat &mask,
                   int 头部H上限, int 头部S下限, int 头部V下限, int 头部高度百分比,
                   int 头部闭运算尺寸, int 右眼H上限, int 右眼S下限, int 右眼V下限,
                   int 右眼凸包修补尺寸, int 黑线V下限,
                   int 地面梯度阈值, int 地面线位置, double 梯度峰值)
{
    std::vector<std::vector<cv::Point>> 初始轮廓;
    cv::findContours(mask, 初始轮廓, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    if (初始轮廓.empty()) return;
    int 最大轮廓序号 = 0;
    for (int 序号 = 1; 序号 < 初始轮廓.size(); 序号++)
        if (cv::contourArea(初始轮廓[序号]) > cv::contourArea(初始轮廓[最大轮廓序号])) 最大轮廓序号 = 序号;
    if (cv::contourArea(初始轮廓[最大轮廓序号]) <= mask.total() * 0.01) return;
    cv::Rect 外接矩形 = cv::boundingRect(初始轮廓[最大轮廓序号]);
    int 图像高度 = 当前帧.rows, 图像宽度 = 当前帧.cols;

    // 头部 HSV
    if (头部高度百分比 > 0)
    {
        int 左边界 = std::max(0, 外接矩形.x - 12);
        int 右边界 = std::min(图像宽度, 外接矩形.x + 外接矩形.width + 12);
        int 上边界 = std::max(0, 外接矩形.y - 12);
        int 下边界 = std::min(图像高度, 外接矩形.y + 外接矩形.height * 头部高度百分比 / 100);
        if (右边界 > 左边界 && 下边界 > 上边界)
        {
            cv::Rect 头部区域(左边界, 上边界, 右边界 - 左边界, 下边界 - 上边界);
            cv::Mat 待处理区域 = mask(头部区域);
            cv::Mat 邻近区域, 头部mask;
            cv::dilate(待处理区域.clone(), 邻近区域, cv::getStructuringElement(
                cv::MORPH_RECT, cv::Size(25, 25)));
            cv::inRange(HSV图(头部区域), cv::Scalar(0, 头部S下限, 头部V下限),
                        cv::Scalar(头部H上限, 255, 255), 头部mask);
            cv::bitwise_and(头部mask, 邻近区域, 头部mask);
            // 特写右眼 HSV
            bool 特写镜头 = 外接矩形.width > 图像宽度 * 0.55 && 外接矩形.y + 外接矩形.height > 图像高度 * 0.98;
            int 中间列 = std::max(0, std::min(头部区域.width, 外接矩形.x + 外接矩形.width / 2 - 头部区域.x));
            if (特写镜头 && 中间列 < 头部区域.width)
            {
                cv::Mat 右眼邻近区域, 右眼mask;
                cv::dilate(待处理区域.clone(), 右眼邻近区域, cv::getStructuringElement(
                    cv::MORPH_ELLIPSE, cv::Size(61, 61)));
                cv::inRange(HSV图(头部区域), cv::Scalar(0, 右眼S下限, 右眼V下限),
                            cv::Scalar(右眼H上限, 255, 255), 右眼mask);
                cv::bitwise_and(右眼mask, 右眼邻近区域, 右眼mask);
                cv::Mat 右半头部mask = 头部mask.colRange(中间列, 头部区域.width);
                cv::bitwise_or(右半头部mask, 右眼mask.colRange(中间列, 头部区域.width),
                               右半头部mask);
            }
            cv::bitwise_or(待处理区域, 头部mask, 待处理区域);
            cv::Mat 修补结果;
            cv::morphologyEx(待处理区域.clone(), 修补结果, cv::MORPH_CLOSE,
                cv::getStructuringElement(cv::MORPH_RECT, cv::Size(7, 7)));
            // 闭运算
            if (头部闭运算尺寸 > 0)
            {
                int 核尺寸 = 2 * (头部闭运算尺寸 / 2) + 1;
                cv::morphologyEx(修补结果, 修补结果, cv::MORPH_CLOSE,
                    cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(核尺寸, 核尺寸)),
                    cv::Point(-1, -1), 1, cv::BORDER_REPLICATE);
            }
            // 全身镜头右半头部保留 HSV 结果，不做头部闭运算
            if (!特写镜头)
            {
                cv::Mat 右半区域 = 修补结果.colRange(中间列, 头部区域.width);
                待处理区域.colRange(中间列, 头部区域.width).copyTo(右半区域);
            }

            // 凸包
            int 眼部下边界 = std::min(头部区域.height, 外接矩形.y - 头部区域.y + 外接矩形.height / 4);
            if (特写镜头 && 右眼凸包修补尺寸 > 0 && 中间列 < 头部区域.width && 眼部下边界 > 0)
            {
                cv::Mat 眼部区域 = 修补结果(cv::Rect(中间列, 0, 头部区域.width - 中间列, 眼部下边界));
                std::vector<std::vector<cv::Point>> 眼部轮廓;
                cv::findContours(眼部区域, 眼部轮廓, cv::RETR_EXTERNAL,
                                 cv::CHAIN_APPROX_SIMPLE);
                if (!眼部轮廓.empty())
                {
                    int 最大眼部轮廓序号 = 0;
                    for (int 序号 = 1; 序号 < 眼部轮廓.size(); 序号++)
                        if (cv::contourArea(眼部轮廓[序号]) >
                            cv::contourArea(眼部轮廓[最大眼部轮廓序号])) 最大眼部轮廓序号 = 序号;
                    std::vector<cv::Point> 凸包;
                    cv::convexHull(眼部轮廓[最大眼部轮廓序号], 凸包);
                    cv::Mat 凸包mask = cv::Mat::zeros(眼部区域.size(), CV_8UC1);
                    std::vector<std::vector<cv::Point>> 凸包数组{凸包};
                    cv::drawContours(凸包mask, 凸包数组, 0, cv::Scalar(255), cv::FILLED);
                    int 核尺寸 = 2 * (右眼凸包修补尺寸 / 2) + 1;
                    cv::Mat 局部邻域;
                    cv::dilate(眼部区域.clone(), 局部邻域, cv::getStructuringElement(
                        cv::MORPH_ELLIPSE, cv::Size(核尺寸, 核尺寸)));
                    cv::bitwise_and(凸包mask, 局部邻域, 凸包mask);
                    cv::bitwise_or(眼部区域, 凸包mask, 眼部区域);
                }
            }
            修补结果.copyTo(待处理区域);
        }
    }

    // 地面黑线：单独 HSV 筛选，不做开闭运算
    if (黑线V下限 == 0 || 梯度峰值 < 地面梯度阈值 ||
        地面线位置 <= 外接矩形.y || 地面线位置 >= 外接矩形.y + 外接矩形.height) return;
    int 起始行 = std::max(0, 地面线位置 - 25), 结束行 = std::min(图像高度, 地面线位置 + 26);
    cv::Mat 待处理区域 = mask.rowRange(起始行, 结束行);
    cv::inRange(HSV图.rowRange(起始行, 结束行), cv::Scalar(0, 40, 黑线V下限),
                cv::Scalar(35, 255, 255), 待处理区域);
}

int main()
{
    // 创建
    cv::Mat 图像;
    cv::Mat 灰度图像;
    cv::Mat HSV图;
    cv::Mat mask;
    std::vector<std::vector<cv::Point>> 轮廓数组;

    // 创建视频
    cv::VideoCapture 视频("./docs/homework.mp4");
    if (!视频.isOpened())
    {
        std::cout << "Failed to open video" << std::endl;
        return -1;
    }

    // 调参
    int 主体S下限 = 25, 主体V下限 = 20, 闭运算半径 = 2;
    int 字幕S下限 = 75; // 0 关闭字幕区域的独立处理
    int 光流开关 = 1, 静止阈值十倍 = 8;
    int 头部H上限 = 85, 头部S下限 = 25, 头部V下限 = 10, 头部高度百分比 = 40;
    int 头部闭运算尺寸 = 9;
    int 右眼H上限 = 95, 右眼S下限 = 12, 右眼V下限 = 3, 右眼凸包修补尺寸 = 25;
    int 黑线V下限 = 80;
    int 地面梯度阈值 = 30, 主体种子百分比 = 90, 倒影种子百分比 = 95;
    cv::namedWindow("识别结果", cv::WINDOW_NORMAL);
    // cv::namedWindow("种子和边界", cv::WINDOW_NORMAL);
    // cv::namedWindow("区域调参", cv::WINDOW_NORMAL);
    // cv::resizeWindow("区域调参", 420, 300);
    cv::resizeWindow("识别结果", 700, 650);
    // cv::resizeWindow("种子和边界", 600, 600);
    // cv::createTrackbar("主体S下限", "识别结果", &主体S下限, 255);
    // cv::createTrackbar("主体V下限", "识别结果", &主体V下限, 255);
    // cv::createTrackbar("字幕S下限", "识别结果", &字幕S下限, 255);
    // cv::createTrackbar("字幕光流", "识别结果", &光流开关, 1);
    // cv::createTrackbar("静止阈值十倍", "识别结果", &静止阈值十倍, 30);
    // cv::createTrackbar("闭运算半径", "识别结果", &闭运算半径, 8);
    // cv::createTrackbar("地面梯度阈值", "识别结果", &地面梯度阈值, 100);
    // cv::createTrackbar("主体种子百分比", "识别结果", &主体种子百分比, 99);
    // cv::createTrackbar("倒影种子百分比", "识别结果", &倒影种子百分比, 99);
    // cv::createTrackbar("头部H上限", "区域调参", &头部H上限, 179);
    // cv::createTrackbar("头部S下限", "区域调参", &头部S下限, 255);
    // cv::createTrackbar("头部V下限", "区域调参", &头部V下限, 255);
    // cv::createTrackbar("头部高度百分比", "区域调参", &头部高度百分比, 65);
    // cv::createTrackbar("头部闭运算尺寸", "区域调参", &头部闭运算尺寸, 41);
    // cv::namedWindow("右眼", cv::WINDOW_NORMAL);
    // cv::resizeWindow("右眼", 420, 180);
    // cv::createTrackbar("右眼H上限", "右眼", &右眼H上限, 179);
    // cv::createTrackbar("右眼S下限", "右眼", &右眼S下限, 255);
    // cv::createTrackbar("右眼V下限", "右眼", &右眼V下限, 255);
    // cv::createTrackbar("右眼凸包修补尺寸", "右眼", &右眼凸包修补尺寸, 61);
    // cv::createTrackbar("黑线V下限", "区域调参", &黑线V下限, 255);

    // 空格键暂停或继续，暂停期间也重新计算当前帧。
    cv::Mat 当前帧;
    bool 暂停 = false;
    std::vector<cv::Mat> 历史帧队列;
    if (!视频.read(当前帧)) return -1;

    // 转化
    while (true)
    {
        图像 = 当前帧.clone();
        cv::cvtColor(图像, HSV图, cv::COLOR_BGR2HSV);
        cv::inRange(
            HSV图,
            cv::Scalar(0, 主体S下限, 主体V下限),
            cv::Scalar(45, 255, 255),
            mask);

        // 字幕区域
        if (字幕S下限 > 0)
        {
            int 上边界 = int(图像.rows * 0.80);
            int 下边界 = int(图像.rows * 0.96);
            int 右边界 = int(图像.cols * 0.30);
            cv::Rect 字幕范围(0, 上边界, 右边界, 下边界 - 上边界);
            cv::Mat 字幕mask;
            cv::inRange(HSV图(字幕范围),
                        cv::Scalar(0, std::max(主体S下限, 字幕S下限), 主体V下限),
                        cv::Scalar(45, 255, 255), 字幕mask);
            cv::Mat 字幕结构元素 = cv::getStructuringElement(
                cv::MORPH_RECT, cv::Size(3, 15));
            cv::morphologyEx(字幕mask, 字幕mask, cv::MORPH_CLOSE, 字幕结构元素);
            cv::Mat 待处理区域 = mask(字幕范围);
            字幕mask.copyTo(待处理区域);
        }

        // 开运算和闭运算
        cv::Mat 结构元素 = cv::getStructuringElement(
            cv::MORPH_RECT, cv::Size(3, 3));
        cv::morphologyEx(mask, mask, cv::MORPH_OPEN, 结构元素);
        if (闭运算半径 > 0)
        {
            int 核尺寸 = 2 * 闭运算半径 + 1;
            结构元素 = cv::getStructuringElement(
                cv::MORPH_RECT, cv::Size(核尺寸, 核尺寸));
            cv::morphologyEx(mask, mask, cv::MORPH_CLOSE, 结构元素);
        }

        // Sobel 检测地面横线
        cv::cvtColor(图像, 灰度图像, cv::COLOR_BGR2GRAY);
        int 侧边宽度 = 图像.cols * 0.15;
        cv::Mat 左侧梯度 = 计算行梯度(灰度图像.colRange(0, 侧边宽度));
        cv::Mat 右侧梯度 = 计算行梯度(灰度图像.colRange(图像.cols - 侧边宽度, 图像.cols));
        cv::Mat 梯度 = (左侧梯度 + 右侧梯度) * 0.5;
        int 搜索起始行 = 图像.rows * 0.60;
        int 搜索结束行 = 图像.rows * 0.80;
        double 梯度峰值;
        cv::Point 峰值坐标;
        cv::minMaxLoc(梯度.rowRange(搜索起始行, 搜索结束行), nullptr, &梯度峰值, nullptr, &峰值坐标);
        int 地面线位置 = 搜索起始行 + 峰值坐标.y;

        // 头部和地面
        分块修补(图像, HSV图, mask, 头部H上限, 头部S下限, 头部V下限,
                      头部高度百分比, 头部闭运算尺寸, 右眼H上限, 右眼S下限, 右眼V下限,
                      右眼凸包修补尺寸, 黑线V下限, 地面梯度阈值, 地面线位置, 梯度峰值);
        // cv::imshow("区域调参", mask);
        // cv::imshow("右眼", mask);

        // 光流
        if (光流开关 && 历史帧队列.size() == 4)
            光流去字幕(当前帧, 历史帧队列.front(), mask, 静止阈值十倍 / 10.0);

        // 轮廓
        cv::findContours(
            mask,
            轮廓数组,
            cv::RETR_EXTERNAL,
            cv::CHAIN_APPROX_SIMPLE);

        int 最大轮廓序号 = -1;
        double 最大面积 = mask.total() * 0.01;
        for (int 序号 = 0; 序号 < 轮廓数组.size(); 序号++)
        {
            double 轮廓面积 = cv::contourArea(轮廓数组[序号]);
            if (轮廓面积 > 最大面积)
            {
                最大面积 = 轮廓面积;
                最大轮廓序号 = 序号;
            }
        }

        cv::Mat 调试图 = 图像.clone();
        mask.setTo(0);
        if (最大轮廓序号 >= 0)
        {
            cv::drawContours(mask, 轮廓数组, 最大轮廓序号, cv::Scalar(255), cv::FILLED);
            cv::Rect 外接矩形 = cv::boundingRect(轮廓数组[最大轮廓序号]);

            // 分水岭
            int 主体种子位置 = std::max(81, std::min(97, 主体种子百分比));
            int 倒影种子位置 = std::max(主体种子位置 + 1, 倒影种子百分比);
            去除倒影(灰度图像, HSV图, mask, 外接矩形, 调试图, 地面线位置, 梯度峰值,
                         地面梯度阈值, 主体种子位置, 倒影种子位置);
        }

        // 绘制轮廓
        std::vector<std::vector<cv::Point>> 最终轮廓数组;
        cv::findContours(mask, 最终轮廓数组,
                         cv::RETR_EXTERNAL,
                         cv::CHAIN_APPROX_SIMPLE);

        int 最终最大轮廓序号 = -1;
        double 最终最大面积 = mask.total() * 0.01;
        for (int 序号 = 0; 序号 < 最终轮廓数组.size(); 序号++)
        {
            double 轮廓面积 = cv::contourArea(最终轮廓数组[序号]);
            if (轮廓面积 > 最终最大面积)
            {
                最终最大面积 = 轮廓面积;
                最终最大轮廓序号 = 序号;
            }
        }
        if (最终最大轮廓序号 >= 0)
            cv::drawContours(图像, 最终轮廓数组, 最终最大轮廓序号,
                             cv::Scalar(0, 0, 255), 2);
        else if (最大轮廓序号 >= 0)
            cv::drawContours(图像, 轮廓数组, 最大轮廓序号,
                             cv::Scalar(0, 0, 255), 2);

        // 显示视频
        cv::imshow("识别结果", 图像);
        // cv::imshow("种子和边界", 调试图);
        int 按键 = cv::waitKey(16);
        if (按键 == 'q' || 按键 == 27) break;
        if (按键 == ' ') 暂停 = !暂停;
        if (按键 == 'r')
        {
            历史帧队列.clear();
            视频.set(cv::CAP_PROP_POS_FRAMES, 0);
            if (!视频.read(当前帧)) break;
        }
        else if (!暂停 || 按键 == 'n')
        {
            历史帧队列.push_back(当前帧.clone());
            if (历史帧队列.size() > 4) 历史帧队列.erase(历史帧队列.begin());
            if (!视频.read(当前帧))
            {
                // 循环播放
                历史帧队列.clear();
                视频.set(cv::CAP_PROP_POS_FRAMES, 0);
                if (!视频.read(当前帧)) break;
            }
        }
    }
    视频.release();
    cv::destroyWindow("识别结果");
    // cv::destroyWindow("种子和边界");
    // cv::destroyWindow("区域调参");
    // cv::destroyWindow("右眼");
    return 0;
}

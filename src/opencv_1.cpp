#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <algorithm>

//普通的处理有以下问题：眼睛识别不准，地面黑线有凸起，脚部识别不准，可能和倒影连一起，字幕被轮廓标出来了等问题
//对应的处理：眼睛，黑线采用单独的HSV参数，脚部使用分水岭算法，采用大轮廓识别，小轮廓去除，防止字幕被识别出来，采用光流法去除字幕区域的静止部分
// main之前先写对应算法，参数非常多，没有写固定数字，而是都是用变量，主要是为了调参

// Sobel 边缘检测
cv::Mat CalculateRowGradient(const cv::Mat &SideImage)
{
    cv::Mat SmoothImage, Gradient, AverageRow;
    cv::GaussianBlur(SideImage.clone(), SmoothImage, cv::Size(5, 5), 0);
    cv::Sobel(SmoothImage, Gradient, CV_32F, 0, 1, 3);
    cv::reduce(cv::abs(Gradient), AverageRow, 1, cv::REDUCE_AVG, CV_32F);
    return AverageRow;
}

// 分水岭算法
void RemoveShadow(cv::Mat &GrayImage, cv::Mat &HSVImage, cv::Mat &mask,
                  cv::Rect Rectangle, cv::Mat &TestImage, int Floor_y, double MaxGradient,
                  int FloorThreshold, int LegPercent, int ShadowPercent)
{
    int ImageHeight = mask.rows;
    int BodyEnd = ImageHeight * LegPercent / 100;
    int ShadowStart = ImageHeight * ShadowPercent / 100;
    //百分数是为了便于调参
    bool FullBody = MaxGradient >= FloorThreshold && Rectangle.y + Rectangle.height > BodyEnd && Floor_y < BodyEnd;
    cv::putText(TestImage, cv::format("floor %.1f | %s", MaxGradient, FullBody ? "wide" : "close-up"),
                cv::Point(12, 40), cv::FONT_HERSHEY_SIMPLEX, 0.8,
                cv::Scalar(0, 255, 255), 2);
    if (!FullBody)//只有不是特写时才处理
        return;

    // 分水岭标记：1 背景，2 主体，3 倒影
    int Top = BodyEnd - 8;
    int StartRow = BodyEnd - Top;
    int EndRow = ShadowStart - Top;
    // 处理对应的行范围
    cv::Mat Watershed = mask.rowRange(Top, ImageHeight);
    cv::Mat Markers(Watershed.size(), CV_32SC1, cv::Scalar(1));
    Markers.setTo(0, Watershed);
    Markers.rowRange(0, StartRow).setTo(2, Watershed.rowRange(0, StartRow));
    Markers.rowRange(EndRow, Watershed.rows).setTo(3, Watershed.rowRange(EndRow, Watershed.rows));
    if (!cv::countNonZero(Markers == 2) || !cv::countNonZero(Markers == 3))
        return;

    cv::Mat TestforWash = TestImage.rowRange(Top, ImageHeight);
    TestforWash.setTo(cv::Scalar(0, 200, 0), Markers == 2);
    TestforWash.setTo(cv::Scalar(255, 80, 0), Markers == 3);

    // S、V、灰度提取
    cv::Mat SImage, VImage, FeatureImage;
    cv::extractChannel(HSVImage, SImage, 1);
    cv::extractChannel(HSVImage, VImage, 2);
    std::vector<cv::Mat> Channels = {
        SImage.rowRange(Top, ImageHeight), VImage.rowRange(Top, ImageHeight), GrayImage.rowRange(Top, ImageHeight)};
    cv::merge(Channels, FeatureImage);
    cv::GaussianBlur(FeatureImage, FeatureImage, cv::Size(3, 3), 0);
    cv::watershed(FeatureImage, Markers);

    cv::Mat Boundary;
    cv::bitwise_and(Markers == -1, Watershed, Boundary);
    mask.rowRange(BodyEnd, ImageHeight).setTo(0, Markers.rowRange(StartRow, Markers.rows) != 2);
    TestforWash.setTo(cv::Scalar(0, 0, 255), Boundary);
}

// 去除字幕，使用光流法
void RemoveSubtitle(const cv::Mat &FrameNow, const cv::Mat &FramePrevious,
                    cv::Mat &mask, double ThresholdforStatic)
{
    int ImageHeight = FrameNow.rows, ImageWidth = FrameNow.cols;
    int SubtitleTop = int(ImageHeight * 0.80), SubtitleBottom = int(ImageHeight * 0.96), SubtitleRight = int(ImageWidth * 0.30);
    int SubtitleTopExtend = std::max(0, SubtitleTop - 40);
    int SubtitleBottomExtend = std::min(ImageHeight, SubtitleBottom + 40);
    int SubtitleRightExtend = std::min(ImageWidth, SubtitleRight + 60);
    cv::Rect SubtitleRegion(0, SubtitleTop, SubtitleRight, SubtitleBottom - SubtitleTop);
    cv::Rect ExtendRegion(0, SubtitleTopExtend, SubtitleRightExtend, SubtitleBottomExtend - SubtitleTopExtend);
    cv::Mat NowGrayImage, PreviousGrayImage, Flow;
    cv::cvtColor(FrameNow(ExtendRegion), NowGrayImage, cv::COLOR_BGR2GRAY);
    cv::cvtColor(FramePrevious(ExtendRegion), PreviousGrayImage, cv::COLOR_BGR2GRAY);
    // 计算光流
    cv::calcOpticalFlowFarneback(NowGrayImage, PreviousGrayImage, Flow,
                                 0.5, 3, 15, 3, 5, 1.2, 0); // pdf抄的默认参数
    std::vector<cv::Mat> FlowComponents;
    cv::split(Flow, FlowComponents);
    cv::Mat MotionImage;
    cv::magnitude(FlowComponents[0], FlowComponents[1], MotionImage);
    cv::Mat LocalMotion = MotionImage(cv::Rect(0, SubtitleTop - SubtitleTopExtend, SubtitleRight, SubtitleBottom - SubtitleTop));

    // 开运算去除凸起
    cv::Mat OpenResult, ProbableRegion;
    cv::morphologyEx(mask, OpenResult, cv::MORPH_OPEN,
                     cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 31)));
    cv::subtract(mask(SubtitleRegion), OpenResult(SubtitleRegion), ProbableRegion);
    cv::Mat MovingRegion = LocalMotion > 2.0;
    cv::dilate(MovingRegion, MovingRegion,
               cv::getStructuringElement(cv::MORPH_RECT, cv::Size(41, 41)));
    cv::Mat StaticRegion = LocalMotion < ThresholdforStatic;
    cv::Mat DeleteRegion;
    cv::bitwise_and(ProbableRegion, StaticRegion, DeleteRegion);
    cv::bitwise_and(DeleteRegion, MovingRegion, DeleteRegion);
    cv::Mat TargetRegion = mask(SubtitleRegion);
    TargetRegion.setTo(0, DeleteRegion);
}

// 头部和地面分块处理，处理眼睛和地面黑线导致的识别问题，简称细节处理
void ProcessDetails(const cv::Mat &FrameNow, const cv::Mat &HSVImage, cv::Mat &mask,
                    int HeadHmax, int HeadSmin, int HeadVmin, int HeadHeightPercent,
                    int HeadCloseSize, int RightEyeHmax, int RightEyeSmin, int RightEyeVmin,
                    int RightEyeHullRegionSize, int FloorLineVmin,
                    int FloorThreshold, int Floor_y, double MaxGradient)
{
    std::vector<std::vector<cv::Point>> InitialContour;
    cv::findContours(mask, InitialContour, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    if (InitialContour.empty())
        return;
    int MaxAreaContourIndex = 0;
    for (int Index = 1; Index < InitialContour.size(); Index++)
        if (cv::contourArea(InitialContour[Index]) > cv::contourArea(InitialContour[MaxAreaContourIndex]))
            MaxAreaContourIndex = Index;
    if (cv::contourArea(InitialContour[MaxAreaContourIndex]) <= mask.total() * 0.01)
        return;
    cv::Rect Rectangle = cv::boundingRect(InitialContour[MaxAreaContourIndex]);
    int ImageHeight = FrameNow.rows, ImageWidth = FrameNow.cols;

    // 头部HSV
    int LeftforHeadProcess = std::max(0, Rectangle.x - 12);
    int HeadRight = std::min(ImageWidth, Rectangle.x + Rectangle.width + 12);
    int HeadTop = std::max(0, Rectangle.y - 12);
    int HeadBottom = std::min(ImageHeight, Rectangle.y + Rectangle.height * HeadHeightPercent / 100);
    cv::Rect HeadRegion(LeftforHeadProcess, HeadTop, HeadRight - LeftforHeadProcess, HeadBottom - HeadTop);
    cv::Mat TargetRegion = mask(HeadRegion);
    cv::Mat ExtendRegion, HeadMask;
    cv::dilate(TargetRegion.clone(), ExtendRegion, cv::getStructuringElement(cv::MORPH_RECT, cv::Size(25, 25)));
    cv::inRange(HSVImage(HeadRegion), cv::Scalar(0, HeadSmin, HeadVmin),
                cv::Scalar(HeadHmax, 255, 255), HeadMask);
    cv::bitwise_and(HeadMask, ExtendRegion, HeadMask);
    // 奶蛙放大时右眼HSV
    bool FullScreen = Rectangle.width > ImageWidth * 0.55 && Rectangle.y + Rectangle.height > ImageHeight * 0.98;
    int MiddleColumnToPierce = Rectangle.x + Rectangle.width / 2 - HeadRegion.x;
    if (FullScreen)
    {
        cv::Mat RightEyeExtendRegion, RightEyeMask;
        cv::dilate(TargetRegion.clone(), RightEyeExtendRegion, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(61, 61)));
        cv::inRange(HSVImage(HeadRegion), cv::Scalar(0, RightEyeSmin, RightEyeVmin),
                    cv::Scalar(RightEyeHmax, 255, 255), RightEyeMask);
        cv::bitwise_and(RightEyeMask, RightEyeExtendRegion, RightEyeMask);
        cv::Mat RightHeadMask = HeadMask.colRange(MiddleColumnToPierce, HeadRegion.width);
        cv::bitwise_or(RightHeadMask, RightEyeMask.colRange(MiddleColumnToPierce, HeadRegion.width),
                       RightHeadMask);
    }
    cv::bitwise_or(TargetRegion, HeadMask, TargetRegion);
    cv::Mat RepairMask;
    cv::morphologyEx(TargetRegion.clone(), RepairMask, cv::MORPH_CLOSE,
                     cv::getStructuringElement(cv::MORPH_RECT, cv::Size(7, 7)));
    // 闭运算
    int KernelSize = 2 * (HeadCloseSize / 2) + 1;
    cv::morphologyEx(RepairMask, RepairMask, cv::MORPH_CLOSE,
                     cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(KernelSize, KernelSize)),
                     cv::Point(-1, -1), 1, cv::BORDER_REPLICATE);
    // 全身镜头右半头部保留 HSV 结果，不做头部闭运算
    if (!FullScreen)
    {
        cv::Mat RightRegion = RepairMask.colRange(MiddleColumnToPierce, HeadRegion.width);
        TargetRegion.colRange(MiddleColumnToPierce, HeadRegion.width).copyTo(RightRegion);
    }

    // 眼睛凸包处理
    int EyeBottom = std::min(HeadRegion.height, Rectangle.y - HeadRegion.y + Rectangle.height / 4);
    if (FullScreen)
    {
        cv::Mat EyeRegion = RepairMask(cv::Rect(MiddleColumnToPierce, 0, HeadRegion.width - MiddleColumnToPierce, EyeBottom));
        std::vector<std::vector<cv::Point>> EyeContour;
        cv::findContours(EyeRegion, EyeContour, cv::RETR_EXTERNAL,
                         cv::CHAIN_APPROX_SIMPLE);
        if (!EyeContour.empty())
        {
            int MaxAreaEyeContourIndex = 0;
            for (int Index = 1; Index < EyeContour.size(); Index++)
                if (cv::contourArea(EyeContour[Index]) >
                    cv::contourArea(EyeContour[MaxAreaEyeContourIndex]))
                    MaxAreaEyeContourIndex = Index;
            std::vector<cv::Point> Hull;
            cv::convexHull(EyeContour[MaxAreaEyeContourIndex], Hull);
            cv::Mat HullMask = cv::Mat::zeros(EyeRegion.size(), CV_8UC1);
            std::vector<std::vector<cv::Point>> HullVector{Hull};
            cv::drawContours(HullMask, HullVector, 0, cv::Scalar(255), cv::FILLED);
            int KernelSize = 2 * (RightEyeHullRegionSize / 2) + 1;
            cv::Mat LocalRepairRegion;
            cv::dilate(EyeRegion.clone(), LocalRepairRegion, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(KernelSize, KernelSize)));
            cv::bitwise_and(HullMask, LocalRepairRegion, HullMask);
            cv::bitwise_or(EyeRegion, HullMask, EyeRegion);
        }
    }
    RepairMask.copyTo(TargetRegion);

    // 地面黑线HSV
    if (FloorLineVmin == 0 || MaxGradient < FloorThreshold ||
        Floor_y <= Rectangle.y || Floor_y >= Rectangle.y + Rectangle.height)
        return;
    int StartRow = std::max(0, Floor_y - 25), EndRow = std::min(ImageHeight, Floor_y + 26);
    cv::Mat FloorLineRegion = mask.rowRange(StartRow, EndRow);
    cv::inRange(HSVImage.rowRange(StartRow, EndRow), cv::Scalar(0, 40, FloorLineVmin),
                cv::Scalar(35, 255, 255), FloorLineRegion);
}

int main()
{
    // 创建
    cv::Mat Image;
    cv::Mat GrayImage;
    cv::Mat HSVImage;
    cv::Mat mask;
    std::vector<std::vector<cv::Point>> Contours;

    // 创建视频
    cv::VideoCapture NaiWaVideo("./docs/homework.mp4");
    if (!NaiWaVideo.isOpened())
    {
        std::cout << "Failed to open video" << std::endl;
        return -1;
    }

    // 调参，包括HSV阈值、闭运算半径、字幕区域、静止阈值、头部区域参数、右眼区域参数、地面黑线参数等
    int BodySmin = 25, BodyVmin = 20, CloseRadius = 2;
    int SubtitleSmin = 75;
    int StaticThreshold10 = 8;
    int HeadHmax = 85, HeadSmin = 25, HeadVmin = 10, HeadHeightPercent = 40;
    int HeadCloseSize = 9;
    int RightEyeHmax = 95, RightEyeSmin = 12, RightEyeVmin = 3, RightEyeHullRegionSize = 25;
    int FloorLineVmin = 80;
    int FloorThreshold = 30, LegPercent = 90, ShadowPercent = 95;
    cv::namedWindow("识别结果", cv::WINDOW_NORMAL);
    // cv::namedWindow("种子和边界", cv::WINDOW_NORMAL);
    // cv::namedWindow("区域调参", cv::WINDOW_NORMAL);
    // cv::resizeWindow("区域调参", 420, 300);
    cv::resizeWindow("识别结果", 700, 650);
    // cv::resizeWindow("种子和边界", 600, 600);
    // cv::createTrackbar("主体S下限", "识别结果", &BodySmin, 255);
    // cv::createTrackbar("主体V下限", "识别结果", &BodyVmin, 255);
    // cv::createTrackbar("字幕S下限", "识别结果", &SubtitleSmin, 255);
    // cv::createTrackbar("静止阈值十倍", "识别结果", &StaticThreshold10, 30);
    // cv::createTrackbar("闭运算半径", "识别结果", &CloseRadius, 8);
    // cv::createTrackbar("地面梯度阈值", "识别结果", &FloorThreshold, 100);
    // cv::createTrackbar("主体种子百分比", "识别结果", &LegPercent, 99);
    // cv::createTrackbar("倒影种子百分比", "识别结果", &ShadowPercent, 99);
    // cv::createTrackbar("头部H上限", "区域调参", &HeadHmax, 179);
    // cv::createTrackbar("头部S下限", "区域调参", &HeadSmin, 255);
    // cv::createTrackbar("头部V下限", "区域调参", &HeadVmin, 255);
    // cv::createTrackbar("头部高度百分比", "区域调参", &HeadHeightPercent, 65);
    // cv::createTrackbar("头部闭运算尺寸", "区域调参", &HeadCloseSize, 41);
    // cv::namedWindow("右眼", cv::WINDOW_NORMAL);
    // cv::resizeWindow("右眼", 420, 180);
    // cv::createTrackbar("右眼H上限", "右眼", &RightEyeHmax, 179);
    // cv::createTrackbar("右眼S下限", "右眼", &RightEyeSmin, 255);
    // cv::createTrackbar("右眼V下限", "右眼", &RightEyeVmin, 255);
    // cv::createTrackbar("右眼凸包修补尺寸", "右眼", &RightEyeHullRegionSize, 61);
    // cv::createTrackbar("黑线V下限", "区域调参", &FloorLineVmin, 255);

    cv::Mat FrameNow;
    std::vector<cv::Mat> FrameQueue;

    cv::VideoWriter ResultVideo(
    "result.mp4",
    cv::VideoWriter::fourcc('m', 'p', '4', 'v'),
    NaiWaVideo.get(cv::CAP_PROP_FPS),
    cv::Size(
        NaiWaVideo.get(cv::CAP_PROP_FRAME_WIDTH),
        NaiWaVideo.get(cv::CAP_PROP_FRAME_HEIGHT)));
    // 逐帧读取视频
    while (NaiWaVideo.read(FrameNow))
    {
        // 大体轮廓处理
        Image = FrameNow.clone();
        cv::cvtColor(Image, HSVImage, cv::COLOR_BGR2HSV);
        cv::inRange(
            HSVImage,
            cv::Scalar(0, BodySmin, BodyVmin),
            cv::Scalar(45, 255, 255),
            mask);

        // 字幕区域划分并处理
        if (SubtitleSmin > 0)
        {
            int SubtitleTop = int(Image.rows * 0.80);
            int SubtitleBottom = int(Image.rows * 0.96);
            int SubtitleRight = int(Image.cols * 0.30);
            cv::Rect SubtitleRectangle(0, SubtitleTop, SubtitleRight, SubtitleBottom - SubtitleTop);
            cv::Mat SubtitleMask;
            cv::inRange(HSVImage(SubtitleRectangle),
                        cv::Scalar(0, std::max(BodySmin, SubtitleSmin), BodyVmin),
                        cv::Scalar(45, 255, 255), SubtitleMask);
            cv::Mat SubtitleKernel = cv::getStructuringElement(
                cv::MORPH_RECT, cv::Size(3, 15));
            cv::morphologyEx(SubtitleMask, SubtitleMask, cv::MORPH_CLOSE, SubtitleKernel);
            cv::Mat TargetRegion = mask(SubtitleRectangle);
            SubtitleMask.copyTo(TargetRegion);
        }

        // 开运算和闭运算处理掩膜
        cv::Mat Kernel = cv::getStructuringElement(
            cv::MORPH_RECT, cv::Size(3, 3));
        cv::morphologyEx(mask, mask, cv::MORPH_OPEN, Kernel);
        int KernelSize = 2 * CloseRadius + 1;
        Kernel = cv::getStructuringElement(
            cv::MORPH_RECT, cv::Size(KernelSize, KernelSize));
        cv::morphologyEx(mask, mask, cv::MORPH_CLOSE, Kernel);

        // Sobel检测地面横线
        cv::cvtColor(Image, GrayImage, cv::COLOR_BGR2GRAY);
        int SideWidth = Image.cols * 0.15;
        cv::Mat LeftGradient = CalculateRowGradient(GrayImage.colRange(0, SideWidth));
        cv::Mat RightGradient = CalculateRowGradient(GrayImage.colRange(Image.cols - SideWidth, Image.cols));
        cv::Mat Gradient = (LeftGradient + RightGradient) * 0.5;
        int SearchStart = Image.rows * 0.60;
        int SearchEnd = Image.rows * 0.80;
        double MaxGradient;
        cv::Point MaxGradientPoint;
        cv::minMaxLoc(Gradient.rowRange(SearchStart, SearchEnd), nullptr, &MaxGradient, nullptr, &MaxGradientPoint);
        int Floor_y = SearchStart + MaxGradientPoint.y;

        // 头部和地面细节处理api
        ProcessDetails(Image, HSVImage, mask, HeadHmax, HeadSmin, HeadVmin,
                       HeadHeightPercent, HeadCloseSize, RightEyeHmax, RightEyeSmin, RightEyeVmin,
                       RightEyeHullRegionSize, FloorLineVmin, FloorThreshold, Floor_y, MaxGradient);
        // cv::imshow("区域调参", mask);
        // cv::imshow("右眼", mask);

        // 光流处理api,删除静态区域
        if (FrameQueue.size() == 4)
            RemoveSubtitle(FrameNow, FrameQueue.front(), mask, StaticThreshold10 / 10.0);

        // 轮廓检测
        cv::findContours(
            mask,
            Contours,
            cv::RETR_EXTERNAL,
            cv::CHAIN_APPROX_SIMPLE);

        int MaxAreaContourIndex = -1;
        double MaxArea = mask.total() * 0.01;
        for (int Index = 0; Index < Contours.size(); Index++)
        {
            double ContourArea = cv::contourArea(Contours[Index]);
            if (ContourArea > MaxArea)
            {
                MaxArea = ContourArea;
                MaxAreaContourIndex = Index;
            }
        }

        cv::Mat TestImage = Image.clone();
        mask.setTo(0);
        if (MaxAreaContourIndex >= 0)
        {
            cv::drawContours(mask, Contours, MaxAreaContourIndex, cv::Scalar(255), cv::FILLED);
            cv::Rect Rectangle = cv::boundingRect(Contours[MaxAreaContourIndex]);

            // 分水岭处理
            int LegSeed = std::max(81, std::min(97, LegPercent));
            int ShadowSeed = std::max(LegSeed + 1, ShadowPercent);
            RemoveShadow(GrayImage, HSVImage, mask, Rectangle, TestImage, Floor_y, MaxGradient,
                         FloorThreshold, LegSeed, ShadowSeed);
        }

        // 绘制轮廓
        std::vector<std::vector<cv::Point>> FinalContours;
        cv::findContours(mask, FinalContours,
                         cv::RETR_EXTERNAL,
                         cv::CHAIN_APPROX_SIMPLE);

        int FinalMaxAreaContourIndex = -1;
        double FinalMaxArea = mask.total() * 0.01;
        for (int Index = 0; Index < FinalContours.size(); Index++)
        {
            double ContourArea = cv::contourArea(FinalContours[Index]);
            if (ContourArea > FinalMaxArea)
            {
                FinalMaxArea = ContourArea;
                FinalMaxAreaContourIndex = Index;
            }
        }
        if (FinalMaxAreaContourIndex >= 0)
            cv::drawContours(Image, FinalContours, FinalMaxAreaContourIndex,
                             cv::Scalar(0, 0, 255), 2);
        else if (MaxAreaContourIndex >= 0)
            cv::drawContours(Image, Contours, MaxAreaContourIndex,
                             cv::Scalar(0, 0, 255), 2);

        ResultVideo.write(Image);
        // 显示视频
        cv::imshow("识别结果", Image);
        // cv::imshow("种子和边界", 调试图);
        if (cv::waitKey(12) == 'q')//正常应该是16.66,但处理需要时间，稍微调快了流速
            break;
        // 光流保留最近4帧
        FrameQueue.push_back(FrameNow.clone());
        if (FrameQueue.size() > 4)
            FrameQueue.erase(FrameQueue.begin());
    }
    ResultVideo.release();
    NaiWaVideo.release();
    cv::destroyWindow("识别结果");
    // cv::destroyWindow("种子和边界");
    // cv::destroyWindow("区域调参");
    // cv::destroyWindow("右眼");
    return 0;
}

//还有眼睛识别，大抡臂时右侧轮廓问题，大体处理完成
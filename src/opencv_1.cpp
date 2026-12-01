#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
int main()
{
    // 创建
    cv::Mat img = cv::imread("./docs/naiwa1.png");
    cv::Mat gray_img;
    cv::Mat hsv_img;
    cv::Mat edges;
    cv::Mat mask;
    std::vector<std::vector<cv::Point>> contours;

    if (img.empty())
    {
        std::cout << "Failed to load image" << std::endl;
        return -1;
    }

    // 创建视频
    cv::VideoCapture cap("./docs/homework.mp4");
    if (!cap.isOpened())
    {
        std::cout << "Failed to open video" << std::endl;
        return -1;
    }

    // 转化
    while (cap.read(img))
    {
        cv::cvtColor(img, hsv_img, cv::COLOR_BGR2HSV);
        cv::inRange(
            hsv_img,
            cv::Scalar(0, 25, 25),
            cv::Scalar(45, 255, 255),
            mask);

        // 轮廓
        cv::findContours(
            mask,
            contours,
            cv::RETR_EXTERNAL,
            cv::CHAIN_APPROX_SIMPLE);

        for (int i = 0; i < contours.size(); i++)
        {
            if (cv::contourArea(contours[i]) > 100000)
            {
                cv::Rect rect = cv::boundingRect(contours[i]);
                // 只修改主体底部 15% 的掩码
                int feet_top = rect.y + static_cast<int>(rect.height * 0.85);
                cv::Rect feet(rect.x, feet_top, rect.width,
                              rect.y + rect.height - feet_top);

                cv::Mat v;
                cv::extractChannel(hsv_img, v, 2);
                cv::Mat feet_v = v(feet);

                // 提取脚底的低明度边界
                cv::Mat black_mask;
                cv::inRange(feet_v, cv::Scalar(0), cv::Scalar(30), black_mask);
                cv::Mat kernel_black = cv::getStructuringElement(
                    cv::MORPH_RECT, cv::Size(9, 3));
                cv::morphologyEx(black_mask, black_mask,
                                 cv::MORPH_CLOSE, kernel_black);
                cv::imshow("Black", black_mask);

                // 每列独立寻找脚底边界，只清除边界下方的像素
                cv::Mat feet_mask = mask(feet);
                for (int x = 0; x < black_mask.cols; ++x)
                {
                    for (int y = 0; y < black_mask.rows; ++y)
                    {
                        if (black_mask.at<uchar>(y, x) != 0)
                        {
                            // 保留边界所在行；没有白点的列不切割
                            if (y + 1 < feet_mask.rows)
                            {
                                feet_mask.col(x).rowRange(y + 1, feet_mask.rows).setTo(0);
                            }
                            break;
                        }
                    }
                }
            }
        }
        cv::findContours(mask, contours,
                         cv::RETR_EXTERNAL,
                         cv::CHAIN_APPROX_SIMPLE);

        for (int i = 0; i < contours.size(); i++)
        {
            if (cv::contourArea(contours[i]) > 100000)
            {
                cv::drawContours(img, contours, i,
                                 cv::Scalar(0, 0, 255), 2);
            }
        }

        // 显示视频
        cv::imshow("Video", img);
        if (cv::waitKey(16.66) == 'q')
            break;
    }
    cap.release();
    cv::destroyWindow("Video");
    return 0;
}

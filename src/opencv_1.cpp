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
                cv::Rect feet(
                    rect.x,
                    rect.y + rect.height * 0.85,
                    rect.width,
                    rect.height * 0.15);
                cv::Mat v;
                cv::extractChannel(hsv_img, v, 2);
                cv::Mat feet_v = v(feet);
                cv::Mat gradient;
                cv::Sobel(feet_v, gradient, CV_32F, 0, 1, 3);
                cv::Mat gradient_show;
                cv::convertScaleAbs(gradient, gradient_show);
                // cv::imshow("Gradient", gradient_show);
                cv::Mat negative_gradient;
                cv::inRange(
                    gradient,
                    cv::Scalar(-10000),
                    cv::Scalar(-50),
                    negative_gradient);
                cv::Mat kernel = cv::getStructuringElement(
                    cv::MORPH_RECT, cv::Size(3, 1));
                cv::morphologyEx(
                    negative_gradient,
                    negative_gradient,
                    cv::MORPH_OPEN,
                    kernel);
                int best_y = -1;
                int max_count = 0;

                // 处理脚部
                cv::Mat black_mask;
                cv::inRange(
                    feet_v,
                    cv::Scalar(0),
                    cv::Scalar(30),
                    black_mask);
                cv::Mat kernel_black =
                    cv::getStructuringElement(
                        cv::MORPH_RECT, cv::Size(9, 3));

                cv::morphologyEx(
                    black_mask,
                    black_mask,
                    cv::MORPH_CLOSE,
                    kernel_black);
                cv::imshow("Black", black_mask);
                std::vector<std::vector<cv::Point>> foot_contours;
                cv::findContours(
                    black_mask,
                    foot_contours,
                    cv::RETR_EXTERNAL,
                    cv::CHAIN_APPROX_SIMPLE);
                cv::drawContours(
                    img(feet),
                    foot_contours,
                    -1,
                    cv::Scalar(0, 0, 255),
                    2);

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

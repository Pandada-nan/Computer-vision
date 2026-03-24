把待识别物体的参考图放在这个目录。

=== 推荐：使用子文件夹（多物体分别识别） ===

  reference_images/
    labubu/          ← 文件夹名 = 物体标签
      front.jpg
      side.jpg
    coke/
      coke1.jpg
      coke2.jpg
    fanta/
      fanta1.jpg
    sprite/
      sprite1.jpg

每个子文件夹的名字就是识别后显示的标签。
系统会同时识别所有子文件夹里的物体，并分别给出位置。

=== 也支持：直接放图片（所有图当同一个物体） ===

  reference_images/
    img1.jpg
    img2.jpg

这种模式下所有图片共享一个标签（默认 labubu）。

=== 拍照建议 ===

每个物体准备 8~20 张图片，覆盖：
1) 正面、侧面、背面
2) 近距离 / 中距离
3) 不同光照
4) 部分遮挡

支持格式：jpg / jpeg / png / bmp / webp

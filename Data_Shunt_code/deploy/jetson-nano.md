你连接 Jetson Nano 小车、进入命令行终端，常用有 3 种方式。最推荐的是 **SSH 远程登录**。

**方式一：接显示器和键盘，直接进 Jetson 终端**

这是第一次配置最稳的方法。

你需要：

```text
HDMI 显示器
USB 键盘
USB 鼠标
Jetson Nano 电源
```

连接后开机，进入 Ubuntu 桌面，打开终端：

```bash
Ctrl + Alt + T
```

然后查看 Jetson 的 IP 地址：

```bash
hostname -I
```

可能输出类似：

```text
192.168.1.57
```

记住这个 IP，后面主机就可以 SSH 登录。

**方式二：主机通过 SSH 连接 Jetson Nano**

前提：你的电脑和小车在同一个网络里。

比如：

```text
电脑连接家里 Wi-Fi
Jetson Nano 也连接同一个 Wi-Fi
```

或者：

```text
电脑和 Jetson 都接到同一个路由器
```

然后在你的 Windows 主机上打开 PowerShell，执行：

```powershell
ssh jetson@192.168.1.57
```

这里：

```text
jetson              是 Jetson 的用户名
192.168.1.57        是 Jetson 的 IP
```

如果你的用户名不是 `jetson`，要换成实际用户名，例如：

```powershell
ssh nvidia@192.168.1.57
```

第一次连接会问：

```text
Are you sure you want to continue connecting?
```

输入：

```text
yes
```

然后输入 Jetson 的登录密码。

成功后你会看到类似：

```bash
jetson@nano:~$
```

这就说明你已经进入小车的命令行终端了。

**方式三：网线直连电脑和小车**

如果没有路由器，也可以用网线直接连接：

```text
电脑网口 ←→ Jetson Nano 网口
```

但这种方式通常需要配置静态 IP，稍微麻烦一点。

例如在 Jetson 上设置：

```text
IP: 192.168.10.2
```

电脑网卡设置：

```text
IP: 192.168.10.1
```

然后电脑执行：

```powershell
ssh jetson@192.168.10.2
```

如果你刚开始，我建议先用方式一或方式二。

**如果你不知道 Jetson 的 IP**

可以在 Jetson 本机终端输入：

```bash
hostname -I
```

或者在 Windows 上查看局域网设备：

```powershell
arp -a
```

如果你知道小车主机名，也可以试：

```powershell
ssh jetson@jetson-nano.local
```

有些系统支持，有些不支持。

**连接成功后常用命令**

查看系统版本：

```bash
lsb_release -a
```

查看 ROS 版本：

```bash
rosversion -d
```

查看当前目录：

```bash
pwd
```

查看文件：

```bash
ls
```

进入 Data-Shunt 项目：

```bash
cd /home/jetson/Data-Shunt/Data_Shunt_code
```

查看相机话题：

```bash
rostopic list
```


第一次：

```text
1. 给 Jetson 接 HDMI 显示器和键盘
2. 登录 Ubuntu
3. 打开终端
4. 输入 hostname -I 查看 IP
5. 在 Windows PowerShell 里 ssh 登录
```

以后就不需要显示器了，直接：

```powershell
ssh jetson@小车IP
```

就能远程进入小车终端。
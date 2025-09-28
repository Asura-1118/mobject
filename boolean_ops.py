# 从__future__导入annotations以支持类型注解的前向引用
from __future__ import annotations

import numpy as np
import pathops  # 导入pathops库，用于路径布尔运算

from manimlib.mobject.types.vectorized_mobject import VMobject  # 导入Manim的向量图形对象类


# 2D图形对象之间的布尔运算
# 代码借鉴自：https://github.com/ManimCommunity/manim/

def _convert_vmobject_to_skia_path(vmobject: VMobject) -> pathops.Path:
    """
    将Manim的向量图形对象(VMobject)转换为skia路径格式
    
    该函数用于将Manim中定义的向量图形对象转换为pathops库可处理的路径格式，
    以便进行后续的布尔运算（如并集、交集、差集等）。
    
    参数:
        vmobject: 要转换的Manim向量图形对象
        
    返回:
        pathops.Path: 转换后的skia路径对象
    """
    # 创建一个空的skia路径对象
    path = pathops.Path()
    
    # 遍历当前图形对象及其所有子图形（包含所有有顶点数据的成员）
    for submob in vmobject.family_members_with_points():
        # 遍历子图形中的每一个子路径
        for subpath in submob.get_subpaths():
            # 将子路径的顶点数据转换为贝塞尔曲线元组
            # 每个元组包含控制点信息，用于构建平滑曲线
            quads = vmobject.get_bezier_tuples_from_points(subpath)
            
            # 获取子路径的起始点（只取x和y坐标，忽略z轴）
            start = subpath[0]
            path.moveTo(*start[:2])  # 将路径移动到起始点
            
            # 遍历所有贝塞尔曲线段，添加到路径中
            for p0, p1, p2 in quads:
                # 添加二次贝塞尔曲线：p1是控制点，p2是终点
                path.quadTo(*p1[:2], *p2[:2])
            
            # 检查路径是否闭合（起点和终点是否相同）
            if vmobject.consider_points_equal(subpath[0], subpath[-1]):
                path.close()  # 闭合路径
    
    # 返回转换后的完整路径
    return path


def _convert_skia_path_to_vmobject(
    path: pathops.Path,
    vmobject: VMobject
) -> VMobject:
    """
    将skia路径对象（pathops.Path）转换回Manim的向量图形对象（VMobject）
    
    该函数是_convert_vmobject_to_skia_path的逆操作，用于将经过布尔运算后的
    skia路径重新转换为Manim可处理的VMobject，从而在动画中展示运算结果。
    
    参数:
        path: 经过布尔运算的skia路径对象
        vmobject: 待填充的VMobject实例（作为转换结果的容器）
        
    返回:
        VMobject: 转换后的向量图形对象（已包含路径信息）
    """
    # 获取skia路径操作的动词枚举（如移动、画线、贝塞尔曲线、闭合路径等）
    PathVerb = pathops.PathVerb
    # 记录当前路径的起点（用于闭合路径时回到起点），初始化为三维坐标（z轴为0）
    current_path_start = np.array([0.0, 0.0, 0.0])
    
    # 遍历skia路径中的每个操作（路径动词+对应点坐标）
    for path_verb, points in path:
        if path_verb == PathVerb.CLOSE:
            # 处理闭合路径：添加一条从当前点到路径起点的线段
            vmobject.add_line_to(current_path_start)
        else:
            # 将二维点坐标（x,y）扩展为三维（x,y,0），适配Manim的3D坐标系统
            points = np.hstack((np.array(points), np.zeros((len(points), 1))))
            
            if path_verb == PathVerb.MOVE:
                # 处理移动操作：移动到新的起点，开始新路径
                for point in points:
                    current_path_start = point  # 更新当前路径起点
                    vmobject.start_new_path(point)  # 启动新路径
            
            elif path_verb == PathVerb.CUBIC:
                # 处理三次贝塞尔曲线：添加三次贝塞尔线段（需要两个控制点和一个终点）
                vmobject.add_cubic_bezier_curve_to(*points)
            
            elif path_verb == PathVerb.LINE:
                # 处理直线：添加从当前点到目标点的线段
                vmobject.add_line_to(points[0])
            
            elif path_verb == PathVerb.QUAD:
                # 处理二次贝塞尔曲线：添加二次贝塞尔线段（需要一个控制点和一个终点）
                vmobject.add_quadratic_bezier_curve_to(*points)
            
            else:
                # 抛出异常处理不支持的路径操作
                raise Exception(f"不支持的路径操作: {path_verb}")
    
    # 反转点的顺序（适应Manim内部的路径处理逻辑）并返回结果
    return vmobject.reverse_points()


class Union(VMobject):
    """
    实现多个向量图形（VMobject）的联合（并集）布尔运算
    
    继承自VMobject，通过将多个图形转换为skia路径，计算它们的并集，
    再将结果转换回VMobject，从而得到图形合并后的效果。
    """
    def __init__(self, *vmobjects: VMobject, **kwargs):
        """
        初始化Union对象，计算多个VMobject的并集
        
        参数:
            *vmobjects: 待进行联合运算的多个向量图形（至少需要2个）
            **kwargs: 传递给父类VMobject的关键字参数（如颜色、填充等属性）
        """
        # 检查输入：至少需要2个图形才能进行联合运算
        if len(vmobjects) < 2:
            raise ValueError("Union运算至少需要2个图形对象。")
        # 调用父类构造函数，初始化基本属性
        super().__init__(** kwargs)
        
        # 创建一个空的skia路径对象，用于存储联合运算的结果
        outpen = pathops.Path()
        # 将所有输入的VMobject转换为skia路径，便于进行布尔运算
        paths = [
            _convert_vmobject_to_skia_path(vmobject)
            for vmobject in vmobjects
        ]
        
        # 执行联合（并集）运算：将所有路径合并为一个整体路径
        pathops.union(paths, outpen.getPen())
        # 将运算结果（skia路径）转换回VMobject，存储到当前实例中
        _convert_skia_path_to_vmobject(outpen, self)


class Difference(VMobject):
    def __init__(self, subject: VMobject, clip: VMobject, **kwargs):
        super().__init__(**kwargs)
        outpen = pathops.Path()
        pathops.difference(
            [_convert_vmobject_to_skia_path(subject)],
            [_convert_vmobject_to_skia_path(clip)],
            outpen.getPen(),
        )
        _convert_skia_path_to_vmobject(outpen, self)


class Intersection(VMobject):
    def __init__(self, *vmobjects: VMobject, **kwargs):
        if len(vmobjects) < 2:
            raise ValueError("At least 2 mobjects needed for Intersection.")
        super().__init__(**kwargs)
        outpen = pathops.Path()
        pathops.intersection(
            [_convert_vmobject_to_skia_path(vmobjects[0])],
            [_convert_vmobject_to_skia_path(vmobjects[1])],
            outpen.getPen(),
        )
        new_outpen = outpen
        for _i in range(2, len(vmobjects)):
            new_outpen = pathops.Path()
            pathops.intersection(
                [outpen],
                [_convert_vmobject_to_skia_path(vmobjects[_i])],
                new_outpen.getPen(),
            )
            outpen = new_outpen
        _convert_skia_path_to_vmobject(outpen, self)


class Exclusion(VMobject):
    def __init__(self, *vmobjects: VMobject, **kwargs):
        if len(vmobjects) < 2:
            raise ValueError("At least 2 mobjects needed for Exclusion.")
        super().__init__(**kwargs)
        outpen = pathops.Path()
        pathops.xor(
            [_convert_vmobject_to_skia_path(vmobjects[0])],
            [_convert_vmobject_to_skia_path(vmobjects[1])],
            outpen.getPen(),
        )
        new_outpen = outpen
        for _i in range(2, len(vmobjects)):
            new_outpen = pathops.Path()
            pathops.xor(
                [outpen],
                [_convert_vmobject_to_skia_path(vmobjects[_i])],
                new_outpen.getPen(),
            )
            outpen = new_outpen
        _convert_skia_path_to_vmobject(outpen, self)
